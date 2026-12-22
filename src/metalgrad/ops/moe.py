"""Sparse mixture-of-experts dispatch: run each token through its k
routed experts only.

Every expert is a SwiGLU MLP stored as two stacked weights,
``gate_up`` (E, 2I, H) and ``down`` (E, H, I)::

    out[t] = sum_j  w[t, j] * down[e] @ (silu(g) * u),   [g; u] = gate_up[e] @ x[t],  e = idx[t, j]

Gathering the weights per token would need (tokens, k, 2I, H) memory,
and looping over experts issues E small matmuls of different sizes.
`moe_dispatch` instead buckets the (token, expert) pairs by expert into
a padded (E, C, H) batch, with C the largest number of tokens any expert
received, and runs two batched matmuls. The work is E * C rows where
tokens * k are needed, so it costs the routing imbalance and nothing
else; with balanced routing that factor is close to 1.

API:
    y = moe_dispatch(x, idx, weights, gate_up, down)             # (R, H)
    y = moe_dispatch(..., impl="dense")    # every expert on every token; reference
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def _dense(x, idx, w, gate_up, down):
    """Every expert on every token, then pick. E / k times the needed work."""
    i = down.shape[2]
    hid = mx.einsum("rh,eih->rei", x, gate_up)                  # (R, E, 2I)
    act = nn.silu(hid[..., :i]) * hid[..., i:]
    out = mx.einsum("rei,ehi->reh", act, down)                  # (R, E, H)
    picked = mx.take_along_axis(out, idx[..., None], axis=1)    # (R, k, H)
    return mx.sum(picked * w[..., None].astype(out.dtype), axis=1)


def bucket_plan(idx: mx.array, num_experts: int, capacity: int | None = None):
    """Where each (token, slot) pair goes in the padded (E, C) batch.

    Returns ``(slot_of_pair, capacity)``: ``slot_of_pair`` (R * k,) int32
    is ``expert * C + rank`` with ``rank`` the pair's position among the
    pairs of the same expert. ``capacity`` defaults to the largest count,
    which needs the counts evaluated (one small sync); pass a fixed value
    to stay lazy, and it raises if an expert overflows it.
    """
    flat = idx.reshape(-1).astype(mx.int32)
    order = mx.argsort(flat)                                   # pairs grouped by expert
    sorted_e = flat[order]
    counts = mx.sum(sorted_e[:, None] == mx.arange(num_experts)[None, :], axis=0)
    largest = int(mx.max(counts))
    if capacity is None:
        capacity = max(largest, 1)
    elif largest > capacity:
        raise ValueError(f"an expert received {largest} tokens, capacity is {capacity}")
    first = mx.cumsum(counts) - counts                         # first sorted position per expert
    rank = mx.arange(flat.shape[0]) - first[sorted_e]
    slot_sorted = sorted_e * capacity + rank
    # back to pair order
    slot = mx.zeros_like(flat).at[order].add(slot_sorted.astype(mx.int32))
    return mx.stop_gradient(slot), capacity


def moe_dispatch(x: mx.array, idx: mx.array, weights: mx.array,
                 gate_up: mx.array, down: mx.array, *, impl: str = "bucket",
                 capacity: int | None = None) -> mx.array:
    """Weighted sum of each token's routed experts.

    x (R, H); idx (R, k) expert numbers; weights (R, k); gate_up
    (E, 2I, H); down (E, H, I). Returns (R, H). Gradients flow to ``x``,
    ``weights`` and both expert weights. ``impl="dense"`` evaluates every
    expert on every token (a reference, E / k times the work).
    """
    if impl == "dense":
        return _dense(x, idx, weights, gate_up, down)
    if impl != "bucket":
        raise ValueError(f"impl must be 'bucket' or 'dense', got {impl!r}")
    r, h = x.shape
    k = idx.shape[1]
    e, _, i = down.shape
    slot, c = bucket_plan(idx, e, capacity)
    token = mx.repeat(mx.arange(r), k)                         # token of each pair
    xg = mx.zeros((e * c, h), dtype=x.dtype).at[slot].add(x[token])
    hid = xg.reshape(e, c, h) @ gate_up.transpose(0, 2, 1)     # (E, C, 2I)
    act = nn.silu(hid[..., :i]) * hid[..., i:]
    out = (act @ down.transpose(0, 2, 1)).reshape(e * c, h)    # (E * C, H)
    picked = out[slot].reshape(r, k, h)                        # padding rows are never read
    return mx.sum(picked * weights[..., None].astype(out.dtype), axis=1)


__all__ = ["moe_dispatch", "bucket_plan"]
