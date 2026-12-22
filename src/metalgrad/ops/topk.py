"""Top-k selection along the last axis: a Metal kernel for long rows,
`mx.argpartition` for short ones (see `topk` for the rule).

The two places a Qwen4-style model needs it:

  * the MoE router: 8 experts out of 256 per token (`topk_router`);
  * the sparse-attention indexer: the best key blocks per query, with
    masked candidates reported as -1 (`topk(..., mask_neg_inf=True)`).

Small k on short rows (the router) has its own kernel, see `_INSERT_SRC`.
Otherwise: 32 GPU threads (one SIMD group) per row. They find the k-th largest
value by a 4-bit-per-pass search over an order-preserving integer key
(8 counting passes, whatever k is), then write the entries above that
threshold and fill up with ties in index order. So the selected *set* is deterministic,
lowest index first among equal values, as a stable sort would give.

Only indices come from the kernel; values are gathered from the input
with `mx.take_along_axis`, which is where the gradient flows.

API:
    values, indices = topk(x, k)                       # sorted, descending
    values, indices = topk(x, k, impl="metal")         # the kernel
    values, indices = topk(x, k, sorted=False)         # set order
    values, indices = topk(x, k, mask_neg_inf=True)    # index -1 where value is -inf
    weights, indices = topk_router(logits, k, norm=False)
"""
from __future__ import annotations

import mlx.core as mx

_TOPK_SRC = """
    // 32 lanes (one SIMD group) per row; lane l owns the contiguous
    // chunk [l*N/32, (l+1)*N/32). Depth per lane is 9 passes over N/32
    // elements, so latency does not grow with N the way a
    // one-thread-per-row scan does.
    uint row = thread_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    if (row >= (uint)ROWS) return;
    uint base = row * (uint)N;
    uint obase = row * (uint)K;
    uint lo = (lane * (uint)N) / 32u;
    uint hi = ((lane + 1u) * (uint)N) / 32u;

    // k-th largest key, 4 bits per pass: the largest T with
    // count(key >= T) >= K. Each lane histograms its chunk into 16 bins
    // relative to the bits already fixed; bins are summed across lanes.
    uint thr = 0u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint shift = 28u - 4u * pass;
        uint h[16];
        for (uint j = 0u; j < 16u; ++j) h[j] = 0u;
        for (uint i = lo; i < hi; ++i) {
            uint b = as_type<uint>(float(x[base + i]));
            uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
            if (key >= thr) h[min((key - thr) >> shift, 15u)] += 1u;
        }
        uint acc = 0u;
        uint pick = 0u;
        for (int c = 15; c >= 1; --c) {
            acc += simd_sum(h[c]);
            if (pick == 0u && acc >= (uint)K) pick = (uint)c;
        }
        thr += pick << shift;
    }

    // entries above the threshold first (lane order = index order),
    // then ties in index order until K slots are filled
    uint g = 0u, t = 0u;
    for (uint i = lo; i < hi; ++i) {
        uint b = as_type<uint>(float(x[base + i]));
        uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
        g += key > thr ? 1u : 0u;
        t += key == thr ? 1u : 0u;
    }
    uint o = simd_prefix_exclusive_sum(g);
    uint ot = simd_sum(g) + simd_prefix_exclusive_sum(t);
    for (uint i = lo; i < hi; ++i) {
        uint b = as_type<uint>(float(x[base + i]));
        uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
        if (key > thr) { idx[obase + o] = (int)i; o += 1u; }
        else if (key == thr) { if (ot < (uint)K) idx[obase + ot] = (int)i; ot += 1u; }
    }
"""

# Short rows, small k: each of the 32 lanes keeps the best K of its
# chunk in a sorted list (insertion, strict ">" so equal values stay in
# index order), then K rounds merge the lanes' lists. The output is
# already sorted by value, which saves the argsort and the two gathers
# that follow the threshold kernel.
_INSERT_SRC = """
    uint row = thread_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    if (row >= (uint)ROWS) return;
    uint base = row * (uint)N;
    uint lo = (lane * (uint)N) / 32u;
    uint hi = ((lane + 1u) * (uint)N) / 32u;
    // this lane's best K, sorted; key 0 marks an empty slot
    uint v[K];
    uint ix[K];
    for (uint j = 0u; j < (uint)K; ++j) { v[j] = 0u; ix[j] = 0u; }
    for (uint i = lo; i < hi; ++i) {
        uint b = as_type<uint>(float(x[base + i]));
        uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
        if (!(key > v[K - 1])) continue;
        uint j = (uint)(K - 1);
        while (j > 0u && key > v[j - 1u]) { v[j] = v[j - 1u]; ix[j] = ix[j - 1u]; j -= 1u; }
        v[j] = key;
        ix[j] = i;
    }
    // K rounds: the largest head among the lanes wins (lowest lane, so
    // lowest index, among equals) and that lane moves to its next entry
    uint head = 0u;
    for (uint r = 0u; r < (uint)K; ++r) {
        uint mine = head < (uint)K ? v[head] : 0u;
        uint best = simd_max(mine);
        uint winner = simd_min(mine == best ? lane : 32u);
        if (winner == lane) {
            idx[row * (uint)K + r] = (int)ix[min(head, (uint)(K - 1))];
            head += 1u;
        }
    }
"""

_kernel = None
_insert_kernel = None
AUTO_METAL_MIN_N = 512
# the insertion kernel: rows up to this long, k up to this large
INSERT_MAX_N = 1024
INSERT_MAX_K = 8


def _topk_indices(x2d: mx.array, k: int) -> mx.array:
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="metalgrad_topk_indices", input_names=["x"], output_names=["idx"],
            source=_TOPK_SRC)
    rows, n = x2d.shape
    (idx,) = _kernel(
        inputs=[x2d], template=[("ROWS", rows), ("N", n), ("K", k)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, k)], output_dtypes=[mx.int32])
    return idx


def _topk_indices_sorted(x2d: mx.array, k: int) -> mx.array:
    """Indices of the k largest, sorted by value (descending), ties lowest index first."""
    global _insert_kernel
    if _insert_kernel is None:
        _insert_kernel = mx.fast.metal_kernel(
            name="metalgrad_topk_insert", input_names=["x"], output_names=["idx"],
            source=_INSERT_SRC)
    rows, n = x2d.shape
    (idx,) = _insert_kernel(
        inputs=[x2d], template=[("ROWS", rows), ("N", n), ("K", k)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, k)], output_dtypes=[mx.int32])
    return idx


def _use_insert(n: int, k: int) -> bool:
    return n <= INSERT_MAX_N and k <= INSERT_MAX_K


def topk_indices_mx(x: mx.array, k: int) -> mx.array:
    """The same selection with MLX ops (`mx.argpartition`); set order is
    unspecified. Baseline for the benchmark and a reference for tests."""
    n = x.shape[-1]
    if k == n:
        return mx.broadcast_to(mx.arange(n, dtype=mx.int32), x.shape)
    # ascending partition, take the tail: no negated copy of the input
    return mx.argpartition(x, kth=n - k, axis=-1)[..., n - k:].astype(mx.int32)


def topk(x: mx.array, k: int, *, sorted: bool = True, mask_neg_inf: bool = False,
         impl: str = "auto") -> tuple[mx.array, mx.array]:
    """Largest ``k`` entries along the last axis: ``(values, indices)``.

    ``k`` is clamped to the axis length. Gradients flow to ``x`` through
    ``values``; ``indices`` are int32 constants. ``sorted=False`` skips
    the final sort of the k results. With ``mask_neg_inf`` an index whose
    value is ``-inf`` is returned as -1 (its value stays ``-inf``).
    NaNs are not supported.

    impl="auto" (default) picks from interleaved timings on an M3 Pro
    (`scripts/bench_topk_ngram.py`): a Metal kernel for long rows
    (``AUTO_METAL_MIN_N`` entries up: threshold search, 1.1-2.1x faster
    than `mx.argpartition`) and for small k on short rows (k <=
    ``INSERT_MAX_K``, rows <= ``INSERT_MAX_N``: per-lane insertion and
    merge, result already sorted); `mx.argpartition` for the rest.
    impl="metal" / "mx" force one. Only the kernels define which of
    several equal values is kept (lowest index first).
    """
    n = x.shape[-1]
    k = min(int(k), n)
    if k < 1:
        raise ValueError("k must be >= 1")
    if impl == "auto":
        impl = "metal" if n >= AUTO_METAL_MIN_N or _use_insert(n, k) else "mx"
    presorted = False
    if impl == "metal":
        flat = mx.stop_gradient(x).astype(mx.float32).reshape(-1, n)
        presorted = _use_insert(n, k)
        pick = _topk_indices_sorted if presorted else _topk_indices
        idx = pick(flat, k).reshape(*x.shape[:-1], k)
    elif impl == "mx":
        idx = topk_indices_mx(mx.stop_gradient(x), k)
    else:
        raise ValueError(f"impl must be 'auto', 'metal' or 'mx', got {impl!r}")
    idx = mx.stop_gradient(idx)
    values = mx.take_along_axis(x, idx, axis=-1)
    if sorted and k > 1 and not presorted:
        order = mx.stop_gradient(mx.argsort(-values, axis=-1))
        values = mx.take_along_axis(values, order, axis=-1)
        idx = mx.take_along_axis(idx, order, axis=-1)
    if mask_neg_inf:
        idx = mx.where(values == -mx.inf, mx.array(-1, dtype=mx.int32), idx)
    return values, idx


def topk_router(logits: mx.array, k: int, *, norm: bool = False,
                impl: str = "auto") -> tuple[mx.array, mx.array]:
    """MoE routing: softmax over experts in float32, keep the ``k``
    largest probabilities, optionally renormalise them to sum to 1.

    Returns ``(weights, expert_indices)`` in the dtype of ``logits``,
    shape ``(..., k)``, sorted by weight. The selection runs on the
    logits (softmax is monotone). With ``norm`` the weights are the
    softmax of the selected logits alone, which equals the renormalised
    gather and never touches the other experts.
    """
    x = logits.astype(mx.float32)
    sel, idx = topk(x, k, sorted=True, impl=impl)
    if norm:
        # renormalised top-k of a softmax = softmax over the selected logits
        w = mx.softmax(sel, axis=-1)
    else:
        w = mx.take_along_axis(mx.softmax(x, axis=-1), idx, axis=-1)
    return w.astype(logits.dtype), idx


__all__ = ["topk", "topk_indices_mx", "topk_router"]
