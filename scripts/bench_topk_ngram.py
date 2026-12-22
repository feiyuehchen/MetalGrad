#!/usr/bin/env python3
"""Top-k and hashed n-gram embedding: Metal kernels against MLX ops.

The variants of one case are timed interleaved (A, B, C, A, B, C, ...),
min of 30 after 3 warm-ups, each call evaluated to completion. At these
sizes (0.2-3 ms) a min of 8 taken variant by variant moved by 2x between
runs on a desktop in use; interleaving puts the drift on every variant
alike. `floor` is an elementwise op on the same input: what any GPU
call costs here.

Shapes are the Qwen4-35B-A3B ones where there is one: 8 of 256 experts
per token, 512 key blocks per query, 16 heads x 128 dims per position
(the table here has 3.2 M rows; the real one 160 M).
"""
from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from metalgrad.ops import (
    NGramHash,
    ngram_compact_rows,
    ngram_embedding,
    ngram_embedding_delta,
    ngram_ids,
    topk,
)


def ab(fns: dict, rounds: int = 30, warm: int = 3) -> dict:
    for f in fns.values():
        for _ in range(warm):
            mx.eval(f())
    best = {k: float("inf") for k in fns}
    for _ in range(rounds):
        for k, f in fns.items():
            t0 = time.perf_counter()
            mx.eval(f())
            best[k] = min(best[k], time.perf_counter() - t0)
    return {k: v * 1e6 for k, v in best.items()}


def show(name: str, r: dict):
    print(f"{name}\n    " + "  ".join(f"{k} {v:.0f}" for k, v in r.items()))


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
    print("times in microseconds\n\n== top-k indices (unsorted) ==")
    for name, shape, k in (("4 of 64, 8192 rows", (8192, 64), 4),
                           ("router: 8 of 256, 4096 rows", (4096, 256), 8),
                           ("64 of 512, 4096 rows", (4096, 512), 64),
                           ("128 of 1024, 2048 rows", (2048, 1024), 128),
                           ("indexer: 512 of 2048, 2048 rows", (2048, 2048), 512),
                           ("2048 of 16384, 256 rows", (256, 16384), 2048),
                           ("sampling: 50 of 32000, 64 rows", (64, 32000), 50)):
        x = mx.array(rng.standard_normal(shape).astype(np.float32))
        mx.eval(x)
        r = ab({"metal": lambda: topk(x, k, sorted=False, impl="metal")[1],
                "mx.argpartition": lambda: topk(x, k, sorted=False, impl="mx")[1],
                "floor": lambda: x * 1})
        show(f"{name}   (mlx / metal = {r['mx.argpartition'] / r['metal']:.2f}x)", r)

    print("\n== hashed n-gram embedding ==")
    spec = NGramHash.build(vocab_size=248320, ngram_size=3, heads_per_ngram=8,
                           vocab_size_base=200_000, eos_token_id=248044)
    for shape in ((4, 2048), (8, 16384)):
        ids_np = rng.integers(0, 248320, shape)
        ids = mx.array(ids_np)
        same = bool(mx.all(ngram_ids(ids, spec) == ngram_ids_mx(ids, spec).astype(mx.int32)))
        r = ab({"metal": lambda: ngram_ids(ids, spec), "mlx int64": lambda: ngram_ids_mx(ids, spec),
                "floor": lambda: ids + 1})
        show(f"ids, {shape[0]} x {shape[1]} tokens, 16 heads (equal: {same}; "
             f"mlx / metal = {r['mlx int64'] / r['metal']:.2f}x)", r)

    table = mx.random.normal((spec.table_rows(512), 128)).astype(mx.float16)
    ids_np = rng.integers(0, 248320, (4, 2048))
    ids = mx.array(ids_np)
    mx.eval(table)
    show("lookup forward, 4 x 2048 tokens, 3.2 M-row fp16 table",
         ab({"gather": lambda: ngram_embedding(ids, table, spec),
             "fused": lambda: ngram_embedding(ids, table, spec, impl="fused"),
             "mlx": lambda: table[ngram_ids_mx(ids, spec)].reshape(4, 2048, -1)}))

    cot = mx.random.normal((4, 2048, 16 * 128)).astype(mx.float16)
    rows, inverse = ngram_compact_rows(ids_np, spec)
    inv = mx.array(inverse)
    delta = mx.zeros((len(rows), 128), dtype=mx.float16)
    mx.eval(cot, inv, delta)
    dense = mx.grad(lambda t: mx.sum(ngram_embedding(ids, t, spec) * cot))
    dense_mx = mx.grad(lambda t: mx.sum(t[ngram_ids_mx(ids, spec)].reshape(4, 2048, -1) * cot))
    sparse = mx.grad(lambda d: mx.sum(ngram_embedding_delta(ids, table, d, inv, spec) * cot))
    r = ab({"dense grad (metal ids)": lambda: dense(table),
            "dense grad (mlx)": lambda: dense_mx(table),
            "row-sparse delta": lambda: sparse(delta)}, rounds=12)
    show(f"forward + backward to the table ({len(rows)} of {table.shape[0]} rows touched; "
         f"dense / sparse = {r['dense grad (metal ids)'] / r['row-sparse delta']:.1f}x)", r)


if __name__ == "__main__":
    main()
