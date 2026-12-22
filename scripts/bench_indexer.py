#!/usr/bin/env python3
"""Router and sparse-attention indexer: Metal top-k kernels against
`mx.argpartition` inside the same pipeline.

Same method as `bench_topk_ngram.py`: variants interleaved, min of 30
after 3 warm-ups, every call evaluated to completion; `floor` is one
elementwise op on the same input. Times in microseconds.

Shapes follow Qwen4-35B-A3B: 8 of 256 experts per token; groups of 4
keys, a budget of 2048 tokens (512 groups) per query.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
from bench_topk_ngram import ab, show

from metalgrad.ops import NGramHash, ngram_ids, topk, topk_router
from metalgrad.ops.indexer import (
    compression_counts,
    compression_groups,
    indexer_mask,
    indexer_scores,
    select_compression_indices,
    selection_mask,
)


def router_mx(logits, k):
    """Softmax, `mx.argpartition`, gather, sort, renormalise."""
    p = mx.softmax(logits, axis=-1)
    n = logits.shape[-1]
    idx = mx.argpartition(logits, kth=n - k, axis=-1)[..., n - k:]
    w = mx.take_along_axis(p, idx, axis=-1)
    order = mx.argsort(-w, axis=-1)
    w = mx.take_along_axis(w, order, axis=-1)
    return w / w.sum(axis=-1, keepdims=True), mx.take_along_axis(idx, order, axis=-1)


def main():
    rng = np.random.default_rng(0)
    print("times in microseconds\n\n== small k, sorted indices ==")
    for name, shape, k in (("router: 8 of 256, 512 rows", (512, 256), 8),
                           ("router: 8 of 256, 4096 rows", (4096, 256), 8),
                           ("4 of 64, 8192 rows", (8192, 64), 4),
                           ("8 of 1024, 2048 rows", (2048, 1024), 8)):
        x = mx.array(rng.standard_normal(shape).astype(np.float32))
        mx.eval(x)
        r = ab({"metal": lambda: topk(x, k, impl="metal")[1],
                "mx.argpartition + sort": lambda: topk(x, k, impl="mx")[1],
                "floor": lambda: x * 1})
        show(f"{name}   (mlx / metal = {r['mx.argpartition + sort'] / r['metal']:.2f}x)", r)
        r = ab({"topk_router": lambda: topk_router(x, k, norm=True),
                "mlx ops": lambda: router_mx(x, k)})
        show(f"    whole router, weights and indices   (mlx / metal = "
             f"{r['mlx ops'] / r['topk_router']:.2f}x)", r)

    print("\n== indexer: one layer, batch 1, groups of 4 ==")
    g, d, heads = 4, 128, 4
    for s, budget in ((2048, 2048), (4096, 2048), (8192, 2048)):
        q = mx.array(rng.standard_normal((1, s, heads, d)).astype(np.float32)).astype(mx.float16)
        keys = mx.array(rng.standard_normal((1, s, d)).astype(np.float32)).astype(mx.float16)
        counts = compression_counts(batch=1, length=s)
        groups, _ = compression_groups(keys, counts, g)
        k = groups.mean(axis=2)
        scores = indexer_scores(q, k)
        mx.eval(q, keys, counts, k, scores)
        sel = select_compression_indices(scores, counts, budget, g)
        r = ab({"group keys": lambda: compression_groups(keys, counts, g)[0],
                "scores": lambda: indexer_scores(q, k),
                "select (metal)": lambda: select_compression_indices(scores, counts, budget, g, impl="metal"),
                "select (mx)": lambda: select_compression_indices(scores, counts, budget, g, impl="mx"),
                "mask from indices": lambda: selection_mask(sel, s),
                "mask (metal)": lambda: indexer_mask(scores, counts, budget, g),
                "floor": lambda: scores * 1}, rounds=12)
        both = r["select (mx)"] + r["mask from indices"]
        show(f"{s} tokens, {scores.shape[-1]} groups, budget {budget}   "
             f"(indices: mlx / metal = {r['select (mx)'] / r['select (metal)']:.1f}x; "
             f"mask: mlx / metal = {both / r['mask (metal)']:.1f}x)", r)

    print("\n== n-gram ids with packed-sequence boundaries ==")
    spec = NGramHash.build(vocab_size=248320, ngram_size=3, heads_per_ngram=8,
                           vocab_size_base=200_000, eos_token_id=248044)
    ids = mx.array(rng.integers(0, 248320, (8, 16384)))
    seq = mx.array(np.cumsum(rng.random((8, 16384)) < 0.01, axis=1))
    mx.eval(ids, seq)
    show("8 x 16384 tokens", ab({"plain": lambda: ngram_ids(ids, spec),
                                 "with seq_idx": lambda: ngram_ids(ids, spec, seq_idx=seq),
                                 "floor": lambda: ids + 1}))


if __name__ == "__main__":
    main()
