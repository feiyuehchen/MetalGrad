"""Top-k selection along the last axis, with a Metal kernel as one
of two implementations (the default is `mx.argpartition`, which
measured faster; see `topk`).

The two places a Qwen4-style model needs it:

  * the MoE router: 8 experts out of 256 per token (`topk_router`);
  * the sparse-attention indexer: the best key blocks per query, with
    masked candidates reported as -1 (`topk(..., mask_neg_inf=True)`).

One GPU thread per row. It finds the k-th largest value by radix select
over an order-preserving integer key (4 histogram passes, whatever k
is), then writes the entries above that threshold and fills up with
ties in index order. So the selected *set* is deterministic,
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
    uint row = thread_position_in_grid.x;
    if (row >= (uint)ROWS) return;
    uint base = row * (uint)N;
    uint obase = row * (uint)K;

    // k-th largest key by radix select: 4 passes of 8 bits, each a
    // 256-bin histogram of the keys that still match the prefix
    uint thr = 0u;
    uint need = (uint)K;
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - 8u * pass;
        uint himask = pass == 0u ? 0u : (0xFFFFFFFFu << (shift + 8u));
        uint hist[256];
        for (uint j = 0u; j < 256u; ++j) hist[j] = 0u;
        for (uint i = 0u; i < (uint)N; ++i) {
            uint b = as_type<uint>(float(x[base + i]));
            uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
            if ((key & himask) == thr) hist[(key >> shift) & 255u] += 1u;
        }
        uint acc = 0u;
        uint bucket = 255u;
        for (; bucket > 0u; --bucket) {
            if (acc + hist[bucket] >= need) break;
            acc += hist[bucket];
        }
        need -= acc;
        thr |= bucket << shift;
    }

    uint o = 0u;
    for (uint i = 0u; i < (uint)N && o < (uint)K; ++i) {
        float v = float(x[base + i]);
        uint b = as_type<uint>(v);
        uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
        if (key > thr) { idx[obase + o] = (int)i; o += 1u; }
    }
    for (uint i = 0u; i < (uint)N && o < (uint)K; ++i) {
        float v = float(x[base + i]);
        uint b = as_type<uint>(v);
        uint key = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
        if (key == thr) { idx[obase + o] = (int)i; o += 1u; }
    }
    for (; o < (uint)K; ++o) idx[obase + o] = 0;       // only reachable with NaNs
"""

_kernel = None


def _topk_indices(x2d: mx.array, k: int) -> mx.array:
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="metalgrad_topk_indices", input_names=["x"], output_names=["idx"],
            source=_TOPK_SRC)
    rows, n = x2d.shape
    (idx,) = _kernel(
        inputs=[x2d], template=[("ROWS", rows), ("N", n), ("K", k)],
        grid=(rows, 1, 1), threadgroup=(min(rows, 256), 1, 1),
        output_shapes=[(rows, k)], output_dtypes=[mx.int32])
    return idx


def topk_indices_mx(x: mx.array, k: int) -> mx.array:
    """The same selection with MLX ops (`mx.argpartition`); set order is
    unspecified. Baseline for the benchmark and a reference for tests."""
    return mx.argpartition(-x, kth=k - 1, axis=-1)[..., :k].astype(mx.int32)


def topk(x: mx.array, k: int, *, sorted: bool = True, mask_neg_inf: bool = False,
         impl: str = "mx") -> tuple[mx.array, mx.array]:
    """Largest ``k`` entries along the last axis: ``(values, indices)``.

    ``k`` is clamped to the axis length. Gradients flow to ``x`` through
    ``values``; ``indices`` are int32 constants. ``sorted=False`` skips
    the final sort of the k results. With ``mask_neg_inf`` an index whose
    value is ``-inf`` is returned as -1 (its value stays ``-inf``).
    NaNs are not supported.

    impl="mx" (default) selects with `mx.argpartition`, which is the
    faster of the two on an M3 Pro (`scripts/bench_topk_ngram.py`).
    impl="metal" uses the kernel: about 0.6-0.75x the speed, but which
    of several equal values is kept is defined (lowest index first).
    """
    n = x.shape[-1]
    k = min(int(k), n)
    if k < 1:
        raise ValueError("k must be >= 1")
    if impl == "metal":
        flat = mx.stop_gradient(x).astype(mx.float32).reshape(-1, n)
        idx = _topk_indices(flat, k).reshape(*x.shape[:-1], k)
    elif impl == "mx":
        idx = topk_indices_mx(mx.stop_gradient(x), k)
    else:
        raise ValueError(f"impl must be 'metal' or 'mx', got {impl!r}")
    idx = mx.stop_gradient(idx)
    values = mx.take_along_axis(x, idx, axis=-1)
    if sorted and k > 1:
        order = mx.stop_gradient(mx.argsort(-values, axis=-1))
        values = mx.take_along_axis(values, order, axis=-1)
        idx = mx.take_along_axis(idx, order, axis=-1)
    if mask_neg_inf:
        idx = mx.where(values == -mx.inf, mx.array(-1, dtype=mx.int32), idx)
    return values, idx


def topk_router(logits: mx.array, k: int, *, norm: bool = False,
                impl: str = "mx") -> tuple[mx.array, mx.array]:
    """MoE routing: softmax over experts in float32, keep the ``k``
    largest probabilities, optionally renormalise them to sum to 1.

    Returns ``(weights, expert_indices)`` in the dtype of ``logits``,
    shape ``(..., k)``, sorted by weight. The selection runs on the
    logits (softmax is monotone); the weights are gathered from the
    probabilities, so the gradient is that of softmax followed by a gather.
    """
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    _, idx = topk(logits, k, sorted=False, impl=impl)
    w = mx.take_along_axis(probs, idx, axis=-1)
    order = mx.stop_gradient(mx.argsort(-w, axis=-1))
    w = mx.take_along_axis(w, order, axis=-1)
    idx = mx.take_along_axis(idx, order, axis=-1)
    if norm:
        w = w / mx.sum(w, axis=-1, keepdims=True)
    return w.astype(logits.dtype), idx


__all__ = ["topk", "topk_router", "topk_indices_mx"]
