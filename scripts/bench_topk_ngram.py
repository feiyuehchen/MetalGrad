#!/usr/bin/env python3
"""Top-k and hashed n-gram embedding: Metal kernels against MLX ops.

Min of 8 runs after 3 warm-ups, each run evaluated to completion.
Shapes are the Qwen4-35B-A3B ones: 8 of 256 experts per token, 512 key
blocks per query, 16 heads x 128 dims per position (the table here is
small: the real one has 160 M rows).
"""
from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from metalgrad.ops import NGramHash, ngram_embedding, ngram_ids, topk
from metalgrad.ops.topk import topk_indices_mx


def bench(fn, n=8, warm=3):
    for _ in range(warm):
        mx.eval(fn())
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        best = min(best, time.perf_counter() - t0)
    return best * 1e6


def ngram_ids_mx(ids, spec):
    """The hash with MLX int64 ops (shifted copies of the sequence)."""
    ids = ids.astype(mx.int64)
    b, t = ids.shape
    pos = mx.arange(t)
    eos_pos = mx.where(ids == spec.eos_token_id, pos[None, :], -1)
    prev = mx.concatenate([mx.full((b, 1), -1), mx.cummax(eos_pos, axis=1)[:, :-1]], axis=1)
    shifted = [ids]
    for s in range(1, spec.ngram_size):
        src = mx.maximum(pos - s, 0)
        valid = ((pos[None, :] - (prev + 1)) >= s) & ((pos[None, :] - s) >= 0)
        shifted.append(mx.where(valid, ids[:, src], spec.eos_token_id))
    blocks = []
    for n in range(2, spec.ngram_size + 1):
        mixed = shifted[0] * mx.array(spec.multipliers[0], dtype=mx.int64)
        for j in range(1, n):
            mixed = mx.bitwise_xor(mixed, shifted[j] * mx.array(spec.multipliers[j], dtype=mx.int64))
        lo = (n - 2) * spec.heads_per_ngram
        sizes = mx.array(spec.head_sizes[lo:lo + spec.heads_per_ngram], dtype=mx.int64)
        offs = mx.array(spec.head_offsets[lo:lo + spec.heads_per_ngram], dtype=mx.int64)
        blocks.append(mx.remainder(mixed[..., None], sizes) + offs)
    return mx.concatenate(blocks, axis=-1)


def main():
    rng = np.random.default_rng(0)
    print(f"{'case':46s} {'metal':>9s} {'mlx':>9s}  ratio (mlx / metal)")
    for name, shape, k in (("router: top-8 of 256, 4096 tokens", (4096, 256), 8),
                           ("indexer: top-512 of 2048, 2048 queries", (2048, 2048), 512)):
        x = mx.array(rng.standard_normal(shape).astype(np.float32))
        a = bench(lambda: topk(x, k, sorted=False)[1])
        b = bench(lambda: topk_indices_mx(x, k))
        print(f"{name:46s} {a:8.0f}u {b:8.0f}u  {b / a:.2f}x   (indices, unsorted)")
        a = bench(lambda: topk(x, k))
        b = bench(lambda: topk(x, k, impl='mx'))
        print(f"{'  values + indices, sorted':46s} {a:8.0f}u {b:8.0f}u  {b / a:.2f}x")

    spec = NGramHash.build(vocab_size=248320, ngram_size=3, heads_per_ngram=8,
                           vocab_size_base=200_000, eos_token_id=248044)
    ids = mx.array(rng.integers(0, 248320, (4, 2048)))
    same = bool(mx.all(ngram_ids(ids, spec) == ngram_ids_mx(ids, spec).astype(mx.int32)))
    a = bench(lambda: ngram_ids(ids, spec))
    b = bench(lambda: ngram_ids_mx(ids, spec))
    print(f"{'n-gram ids, 4 x 2048 tokens, 16 heads':46s} {a:8.0f}u {b:8.0f}u  {b / a:.2f}x   (equal: {same})")
    table = mx.random.normal((spec.table_rows(512), 128)).astype(mx.float16)
    mx.eval(table)
    g = bench(lambda: ngram_embedding(ids, table, spec))
    f = bench(lambda: ngram_embedding(ids, table, spec, impl="fused"))
    m = bench(lambda: table[ngram_ids_mx(ids, spec)].reshape(4, 2048, -1))
    print(f"{'n-gram embedding forward (3.2 M-row table)':46s} gather {g:.0f}u, fused {f:.0f}u, mlx {m:.0f}u")
    cot = mx.random.normal((4, 2048, 16 * 128)).astype(mx.float16)
    for impl in ("gather", "fused"):
        fn = mx.grad(lambda t: mx.sum(ngram_embedding(ids, t, spec, impl=impl) * cot))
        print(f"{'  forward + backward to the table, ' + impl:46s} {bench(lambda: fn(table)):8.0f}u")
    fn = mx.grad(lambda t: mx.sum(t[ngram_ids_mx(ids, spec)].reshape(4, 2048, -1) * cot))
    print(f"{'  forward + backward to the table, mlx':46s} {bench(lambda: fn(table)):8.0f}u")


if __name__ == "__main__":
    main()
