"""Sparse-attention indexer (Qwen4's query-selected attention).

Each query attends to a budget of past tokens instead of all of them.
An indexer picks them: keys are pooled in groups of ``group_size``
consecutive valid tokens, every query scores the complete groups that
lie before it, the best ``budget // group_size`` groups are kept and
expanded back into token positions, and the tokens of the query's own
unfinished group are appended.

Padding is described by *counts*: a ``(B, L + 1)`` array of cumulative
valid-token counts, ``counts[b, i]`` = valid tokens among the first
``i`` (`compression_counts`). Several sequences packed into one row use
`packed_compression_counts`, where every sequence starts a new group and
a jump in the counts marks the boundary.

Pieces, in the order a layer uses them::

    counts = compression_counts(padding_mask)                       # once per batch
    groups, tail = compression_groups(keys, counts, group_size)     # (B, G, g, D)
    k = <pool, normalise, rotate groups>                            # the model's own
    idx = indexer_select(q, k, counts, budget, group_size)          # (B, Q, budget + g - 1), -1 = none
    mask = selection_mask(idx, kv_length)                           # (B, Q, kv_length) bool

    mask = indexer_mask(scores, counts, budget, group_size)         # the same mask, no index tensor

Selection is one Metal kernel (`_HEAD`): 32 threads per query mask the
groups the query may not see, find the score of the last group that
fits the budget (the threshold search of `metalgrad.ops.topk`), and
write either the token positions or the attention mask row. impl="mx"
does the same with MLX ops and is the reference in the tests.

The arithmetic follows `transformers`' `prepare_compression_groups` and
`select_compression_indices`. Differences in the kernel path: the
selected groups are not in score order (those above the threshold come
in index order, then the ones equal to it; the set is the same), and of
groups with exactly the same score the lower index wins.
"""
from __future__ import annotations

import math

import mlx.core as mx

from metalgrad.ops.topk import topk


def compression_counts(padding_mask: mx.array | None = None, *,
                       batch: int | None = None, length: int | None = None) -> mx.array:
    """Cumulative valid-token counts ``(B, L + 1)`` int32, starting at 0.

    ``padding_mask`` (B, L): 1 for a real token, 0 for padding. Without
    one, give ``batch`` and ``length`` for a batch with no padding."""
    if padding_mask is None:
        if batch is None or length is None:
            raise ValueError("give padding_mask, or batch and length")
        return mx.broadcast_to(mx.arange(length + 1, dtype=mx.int32), (batch, length + 1))
    csum = mx.cumsum(padding_mask.astype(mx.int32), axis=-1)
    return mx.concatenate([mx.zeros((padding_mask.shape[0], 1), dtype=mx.int32), csum], axis=1)


def packed_compression_counts(cu_seq_lens, group_size: int) -> mx.array:
    """Counts for one row that holds several sequences back to back.

    ``cu_seq_lens``: cumulative lengths, ``[0, len0, len0 + len1, ...]``.
    Every sequence is moved to the next group boundary, which leaves at
    least one unused slot between two sequences; the 1-D result starts
    with a negative run that reserves room for those slots."""
    cu = [int(v) for v in cu_seq_lens]
    if cu[0] != 0 or any(b <= a for a, b in zip(cu, cu[1:])):
        raise ValueError("cu_seq_lens must start at 0 and increase")
    counts, used = [], 0
    for a, b in zip(cu, cu[1:]):
        counts.extend(range(used + 1, used + (b - a) + 1))
        used += ((b - a) // group_size + 1) * group_size
    capacity = (len(cu) - 2) * group_size
    return mx.array(list(range(-capacity, 1)) + counts, dtype=mx.int32)


def _query_counts(counts: mx.array, length: int) -> mx.array:
    """The last ``length + 1`` counts as ``(B', length + 1)``."""
    c = counts if counts.ndim == 2 else counts[None, :]
    return c[:, -(length + 1):].astype(mx.int32)


def compression_groups(states: mx.array, counts: mx.array, group_size: int,
                       tail: mx.array | None = None) -> tuple[mx.array, mx.array]:
    """Lay the valid tokens of ``states`` (B, S, D) out in groups.

    Returns ``(groups, tail)``: ``groups`` (B, G, group_size, D) with
    ``G = ceil(S / group_size)`` (more for packed counts), unused slots
    zero, and ``tail`` (B, group_size, D), the last, unfinished group.
    Give that tail back on the next call, with counts that cover the
    whole history, to continue: its tokens open the first group.
    Differentiable with respect to ``states`` and ``tail``."""
    b, s, d = states.shape
    g = group_size
    c = _query_counts(counts, s)
    cand_len = counts.shape[-1] - 1 if counts.ndim == 1 else s
    n_cand = (cand_len + g - 1) // g
    past = c[:, :1] // g
    new = c[:, -1] // g - past[:, 0]
    if tail is None:
        window = mx.zeros((b, (n_cand + 1) * g, d), dtype=states.dtype)
    else:
        window = mx.concatenate(
            [tail.astype(states.dtype), mx.zeros((b, n_cand * g, d), dtype=states.dtype)], axis=1)
    slots = mx.maximum(c[:, 1:] - 1 - past * g, 0)
    valid = (c[:, 1:] - c[:, :-1]) > 0
    slots = mx.broadcast_to(slots, (b, s))
    rows = mx.broadcast_to(mx.arange(b)[:, None], (b, s))
    window = window.at[rows, slots].add(mx.where(valid[..., None], states, 0))
    groups = window.reshape(b, n_cand + 1, g, d)
    new = mx.broadcast_to(new, (b,))
    return groups[:, :-1], groups[mx.arange(b), new]


# One SIMD group computes a tile of 16 queries x 32 groups as 8x8 blocks:
# the products of one head stay in registers, are clipped at zero and
# added to the tile's total, and only the total is written. As a matmul
# followed by a reduction, the (queries, heads, groups) product goes out
# to memory and back, which costs twice the matmul itself.
_SCORE_SRC = """
    uint tq = threadgroup_position_in_grid.x, tg = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    const device float* qb = q + (b * (uint)NQ + tq * 16u) * (uint)(H * D);
    const device float* kb = k + (b * (uint)G + tg * 32u) * (uint)D;
    simdgroup_float8x8 total[2][4];
    for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 4u; ++j) total[i][j] = simdgroup_float8x8(0.0f);
    for (uint h = 0u; h < (uint)H; ++h) {
        simdgroup_float8x8 acc[2][4];
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
        for (uint p = 0u; p < (uint)D; p += 8u) {
            simdgroup_float8x8 a[2], c;
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(a[i], qb + i * 8u * (uint)(H * D) + h * (uint)D + p, (ulong)(H * D));
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(c, kb + j * 8u * (uint)D + p, (ulong)D, ulong2(0, 0), true);
                for (uint i = 0u; i < 2u; ++i) simdgroup_multiply_accumulate(acc[i][j], a[i], c, acc[i][j]);
            }
        }
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 4u; ++j) {
            thread auto& t = reinterpret_cast<thread float2&>(total[i][j]);
            t += max(reinterpret_cast<thread float2&>(acc[i][j]), 0.0f);
        }
    }
    device float* o = out + (b * (uint)NQ + tq * 16u) * (uint)G + tg * 32u;
    for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 4u; ++j)
        simdgroup_store(total[i][j], o + i * 8u * (uint)G + j * 8u, (ulong)G);
"""


def indexer_scores(q: mx.array, k: mx.array, *, impl: str = "metal") -> mx.array:
    """Score of every key group for every query.

    ``q`` (B, Q, H, D) query heads, ``k`` (B, G, D) pooled keys ->
    ``(B, Q, G)`` float32: ``sum_h relu(q_h . k) / sqrt(D)``. Constants
    for the gradient: a selection is not differentiable. impl="mx" is
    one matmul and a sum (differentiable)."""
    b, nq, h, d = q.shape
    if impl == "mx":
        s = q.astype(mx.float32).reshape(b, nq * h, d) @ k.astype(mx.float32).swapaxes(1, 2)
        return mx.maximum(s, 0).reshape(b, nq, h, -1).sum(axis=2) / math.sqrt(d)
    if impl != "metal":
        raise ValueError(f"impl must be 'metal' or 'mx', got {impl!r}")
    g = k.shape[1]
    pq, pg, pd = -nq % 16, -g % 32, -d % 8
    q_ = mx.stop_gradient(q).astype(mx.float32)
    k_ = mx.stop_gradient(k).astype(mx.float32)
    if pq or pd:
        q_ = mx.pad(q_, [(0, 0), (0, pq), (0, 0), (0, pd)])
    if pg or pd:
        k_ = mx.pad(k_, [(0, 0), (0, pg), (0, pd)])
    if "score" not in _kernels:
        _kernels["score"] = mx.fast.metal_kernel(
            name="metalgrad_indexer_scores", input_names=["q", "k"], output_names=["out"],
            source=_SCORE_SRC,
            header="#include <metal_simdgroup_matrix>\nusing namespace metal;\n")
    (out,) = _kernels["score"](
        inputs=[q_, k_],
        template=[("NQ", nq + pq), ("G", g + pg), ("H", h), ("D", d + pd)],
        grid=((nq + pq) // 16 * 32, (g + pg) // 32, b), threadgroup=(32, 1, 1),
        output_shapes=[(b, nq + pq, g + pg)], output_dtypes=[mx.float32])
    return mx.stop_gradient(out[:, :nq, :g] / math.sqrt(d))


# Shared by both kernels. A group the query may not see, or a score of
# -inf, gets key 0; every other float maps to a key >= 1 that sorts like
# the float. After the search, `thr` is the key of the last group inside
# the budget (0 if the query sees fewer groups than the budget holds),
# `above` counts the groups over it, and ties are admitted in index order.
_HEAD = """
    uint qi = thread_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    if (qi >= (uint)NQ) return;
    uint brow = qi / (uint)Q;
    int first = qinfo[qi * 3u];
    int complete = qinfo[qi * 3u + 1u];
    int qc = qinfo[qi * 3u + 2u];
    uint base = qi * (uint)G;
    uint lo = (lane * (uint)G) / 32u;
    uint hi = ((lane + 1u) * (uint)G) / 32u;
    #define KEY(i, dst) { \\
        uint b_ = as_type<uint>(float(scores[base + (i)])); \\
        dst = (b_ & 0x80000000u) != 0u ? ~b_ : (b_ | 0x80000000u); \\
        if ((int)(i) < first || (int)(i) >= complete || b_ == 0xFF800000u) dst = 0u; }

    uint thr = 0u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint shift = 28u - 4u * pass;
        uint h[16];
        for (uint j = 0u; j < 16u; ++j) h[j] = 0u;
        for (uint i = lo; i < hi; ++i) {
            uint key; KEY(i, key)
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
    uint n_above = 0u, n_tie = 0u;
    for (uint i = lo; i < hi; ++i) {
        uint key; KEY(i, key)
        n_above += key > thr ? 1u : 0u;
        n_tie += key == thr ? 1u : 0u;
    }
    uint o = simd_prefix_exclusive_sum(n_above);
    uint above = simd_sum(n_above);
    uint ot = above + simd_prefix_exclusive_sum(n_tie);
"""

# Token positions: every selected group expands to GS positions through
# the rank -> position table; lane 0 pads up to the budget and adds the tail.
_WRITE_IDX = """
    uint obase = qi * (uint)WIDTH;
    uint mbase = brow * (uint)MAPLEN + 1u;
    for (uint i = lo; i < hi; ++i) {
        uint key; KEY(i, key)
        uint slot = 0xFFFFFFFFu;
        if (key > thr) { slot = o; o += 1u; }
        else if (key == thr) { if (ot < (uint)K) slot = ot; ot += 1u; }
        if (slot == 0xFFFFFFFFu) continue;
        for (uint j = 0u; j < (uint)GS; ++j)
            out[obase + slot * (uint)GS + j] = key == 0u ? -1 : map[mbase + i * (uint)GS + j];
    }
    if (lane == 0u) {
        for (uint j = (uint)K * (uint)GS; j < (uint)BUDGET; ++j) out[obase + j] = -1;
        for (uint j = 0u; j < (uint)TAIL; ++j) {
            int rank = complete * GS + (int)j;
            out[obase + (uint)BUDGET + j] = rank < qc ? map[mbase + (uint)rank] : -1;
        }
    }
"""

# Mask row: the last admitted tie is the cutoff; then every key/value
# position looks up its own group.
_WRITE_MASK = """
    int last = -1;
    for (uint i = lo; i < hi; ++i) {
        uint key; KEY(i, key)
        if (key == thr) { if (ot < (uint)K) last = (int)i; ot += 1u; }
    }
    int cutoff = thr == 0u ? -1 : simd_max(last);
    uint plo = (lane * (uint)KV) / 32u;
    uint phi = ((lane + 1u) * (uint)KV) / 32u;
    for (uint p = plo; p < phi; ++p) {
        int rank = map[brow * (uint)MAPLEN + p];
        bool sel = false;
        if (rank >= 0) {
            int c = rank / GS;
            if (c < G) {
                uint key; KEY((uint)c, key)
                sel = key > thr || (key == thr && c <= cutoff);
            }
            if (TAIL != 0 && c == complete && rank < qc) sel = true;
        }
        out[qi * (uint)KV + p] = sel;
    }
"""

_kernels: dict = {}


def _kernel(kind: str):
    if kind not in _kernels:
        _kernels[kind] = mx.fast.metal_kernel(
            name=f"metalgrad_indexer_{kind}", input_names=["scores", "qinfo", "map"],
            output_names=["out"], source=_HEAD + (_WRITE_IDX if kind == "idx" else _WRITE_MASK))
    return _kernels[kind]


def _query_info(counts: mx.array, nq: int, g: int):
    """Per query: first visible group, number of complete groups, valid tokens so far."""
    c2 = (counts if counts.ndim == 2 else counts[None, :]).astype(mx.int32)
    c = c2[:, -(nq + 1):]
    inc = c[:, 1:] - c[:, :-1]
    qc = mx.where(inc == 0, 0, c[:, 1:])
    # a jump in the counts marks the start of a packed sequence
    first = mx.cummax(mx.where(inc > 1, qc - 1, 0), axis=1) // g
    return c2, first, qc // g, qc


def _rank_table(counts2d: mx.array) -> mx.array:
    """``table[:, r + 1]`` = position of the valid token of rank ``r``
    (``table[:, 0]`` = -1): (number of counts <= r) - 1 + counts[0, 0].
    Counts never exceed their own length, so a table over the values
    replaces a binary search per element."""
    bc, length = counts2d.shape
    shifted = mx.clip(counts2d, -1, length) + 1
    rows = mx.broadcast_to(mx.arange(bc)[:, None], (bc, length))
    hist = mx.zeros((bc, length + 2), dtype=mx.int32).at[rows, shifted].add(1)
    return mx.cumsum(hist, axis=1) - 1 + counts2d[0, 0]


def _position_ranks(counts2d: mx.array, kv_length: int) -> mx.array:
    """Rank of the token at every key/value position, -1 for padding."""
    lead = max(0, -int(counts2d[0, 0].item()))           # reserved negative run
    valid = counts2d[:, 1:] > counts2d[:, :-1]
    ranks = mx.where(valid, counts2d[:, 1:] - 1, -1)[:, lead:]
    have = ranks.shape[1]
    if have >= kv_length:
        return ranks[:, :kv_length]
    pad = mx.full((ranks.shape[0], kv_length - have), -1, dtype=mx.int32)
    return mx.concatenate([ranks, pad], axis=1)


def _run_kernel(kind, scores, counts, budget, g, include_tail, kv_length=None):
    b, nq, n_groups = scores.shape
    c2, first, complete, qc = _query_info(counts, nq, g)
    qinfo = mx.broadcast_to(mx.stack([first, complete, qc], axis=-1), (b, nq, 3))
    k = min(budget // g, n_groups)
    tail = g - 1 if include_tail else 0
    if kind == "idx":
        table = _rank_table(c2)
        # ranks looked up: selected groups (< complete * g) and the tail (< qc)
        need = n_groups * g + 1
        if table.shape[1] < need:
            pad = mx.full((table.shape[0], need - table.shape[1]), -1, dtype=mx.int32)
            table = mx.concatenate([table, pad], axis=1)
        width = budget + tail
        shape, dtype = (b, nq, width), mx.int32
        extra = [("WIDTH", width), ("BUDGET", budget)]
    else:
        table = _position_ranks(c2, kv_length)
        shape, dtype = (b, nq, kv_length), mx.bool_
        extra = [("KV", kv_length)]
    table = mx.broadcast_to(table, (b, table.shape[1]))
    (out,) = _kernel(kind)(
        inputs=[mx.stop_gradient(scores).astype(mx.float32).reshape(-1),
                qinfo.reshape(-1), table.reshape(-1)],
        template=[("NQ", b * nq), ("Q", nq), ("G", n_groups), ("K", k), ("GS", g),
                  ("MAPLEN", table.shape[1]), ("TAIL", tail), *extra],
        grid=(32, b * nq, 1), threadgroup=(32, 1, 1),
        output_shapes=[shape], output_dtypes=[dtype])
    return mx.stop_gradient(out)


def _rank_to_position(counts2d: mx.array, ranks: mx.array) -> mx.array:
    table = _rank_table(counts2d)
    b = ranks.shape[0]
    flat = mx.clip(ranks.reshape(b, -1), -1, counts2d.shape[1]) + 1
    pos = mx.take_along_axis(mx.broadcast_to(table, (b, table.shape[1])), flat, axis=1)
    return pos.reshape(ranks.shape)


def select_compression_indices(scores: mx.array, counts: mx.array, budget: int,
                               group_size: int, *, include_tail: bool = True,
                               impl: str = "auto") -> mx.array:
    """Token positions each query attends to.

    ``scores`` (B, Q, G) as from `indexer_scores`; ``counts`` as above,
    its last ``Q + 1`` entries describing the queries. A query sees the
    groups that are complete before it and belong to its own packed
    sequence; the best ``budget // group_size`` are expanded to
    ``budget`` positions. With ``include_tail`` the up to
    ``group_size - 1`` tokens of the query's unfinished group follow,
    outside the budget. Returns int32 ``(B, Q, budget [+ group_size - 1])``
    positions into the key/value sequence, -1 where there is nothing.
    Not differentiable.

    impl="auto" / "metal": the fused kernel; same set, not in score order.
    impl="mx": MLX ops around `mx.argpartition`; groups in score order,
    as the reference returns them."""
    if impl not in ("auto", "metal", "mx"):
        raise ValueError(f"impl must be 'auto', 'metal' or 'mx', got {impl!r}")
    if budget < group_size:
        raise ValueError("budget must hold at least one group")
    if impl != "mx":
        return _run_kernel("idx", scores, counts, budget, group_size, include_tail)
    b, nq, n_groups = scores.shape
    g = group_size
    c2, first, complete, qc = _query_info(counts, nq, g)
    cand = mx.arange(n_groups, dtype=mx.int32)
    invalid = (cand < first[..., None]) | (cand >= complete[..., None])
    masked = mx.where(invalid, -mx.inf, mx.stop_gradient(scores).astype(mx.float32))
    _, groups = topk(masked, min(budget // g, n_groups), mask_neg_inf=True, impl="mx")
    offs = mx.arange(g, dtype=mx.int32)
    ranks = mx.maximum(groups[..., None] * g + offs, -1).reshape(b, nq, -1)
    if ranks.shape[-1] < budget:
        pad = mx.full((b, nq, budget - ranks.shape[-1]), -1, dtype=mx.int32)
        ranks = mx.concatenate([ranks, pad], axis=-1)
    if include_tail and g > 1:
        tail = complete[..., None] * g + offs[:-1]
        tail = mx.where(tail >= qc[..., None], -1, tail)
        ranks = mx.concatenate([ranks, mx.broadcast_to(tail, (b, nq, g - 1))], axis=-1)
    return mx.stop_gradient(_rank_to_position(c2, ranks))


def indexer_select(q: mx.array, k: mx.array, counts: mx.array, budget: int,
                   group_size: int, *, include_tail: bool = True,
                   impl: str = "auto") -> mx.array:
    """`indexer_scores` then `select_compression_indices`."""
    return select_compression_indices(indexer_scores(q, k), counts, budget, group_size,
                                      include_tail=include_tail, impl=impl)


def indexer_mask(scores: mx.array, counts: mx.array, budget: int, group_size: int, *,
                 kv_length: int | None = None, include_tail: bool = True) -> mx.array:
    """The attention mask of `select_compression_indices`, written by the
    kernel directly: boolean ``(B, Q, kv_length)``, true where the query
    attends. ``kv_length`` defaults to ``Q`` (no cache). Equal to
    ``selection_mask(select_compression_indices(...), kv_length)``."""
    if budget < group_size:
        raise ValueError("budget must hold at least one group")
    kv = scores.shape[1] if kv_length is None else kv_length
    return _run_kernel("mask", scores, counts, budget, group_size, include_tail, kv)


def selection_mask(indices: mx.array, kv_length: int) -> mx.array:
    """Boolean ``(..., kv_length)`` mask, true at the selected positions;
    -1 and out-of-range entries select nothing. Add a head axis
    (``mask[:, None]``) to pass it to scaled dot-product attention."""
    lead = indices.shape[:-1]
    n = math.prod(lead)
    flat = indices.reshape(n, -1)
    ok = (flat >= 0) & (flat < kv_length)
    safe = mx.where(ok, flat, kv_length)
    rows = mx.broadcast_to(mx.arange(n)[:, None], flat.shape)
    hit = mx.zeros((n, kv_length + 1), dtype=mx.int32).at[rows, safe].add(1)
    return (hit[:, :kv_length] > 0).reshape(*lead, kv_length)


__all__ = [
    "compression_counts",
    "compression_groups",
    "indexer_mask",
    "indexer_scores",
    "indexer_select",
    "packed_compression_counts",
    "select_compression_indices",
    "selection_mask",
]
