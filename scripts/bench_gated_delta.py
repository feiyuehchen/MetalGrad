#!/usr/bin/env python3
"""Gated delta rule at one Qwen4-35B-A3B layer's size (16 key heads, 32
value heads, 128 x 128 state per head), batch 1.

`chunked` is the usual fast form (chunks of 64 tokens, one triangular
system per chunk) in MLX ops, the system inverted by forward substitution
as `transformers` does where it has no solver: MLX solves triangular
systems on the CPU only. Times in ms, interleaved, min of 6.
"""
from __future__ import annotations

import subprocess
import sys

import mlx.core as mx
from bench_topk_ngram import ab

from metalgrad.ops import gated_delta


def chunked(q, k, v, decay, beta, c=64):
    rep = v.shape[2] // q.shape[2]
    q, k = mx.repeat(q, rep, axis=2), mx.repeat(k, rep, axis=2)
    q, k, v = (a.swapaxes(1, 2) for a in (q, k, v))                  # (B, H, T, D), T a multiple of c
    b, h, t, _ = v.shape
    n = t // c
    q, k, v = (a.reshape(b, h, n, c, -1) for a in (q, k, v))
    be = beta.swapaxes(1, 2).reshape(b, h, n, c, 1)
    cum = mx.cumsum(mx.log(decay).swapaxes(1, 2).reshape(b, h, n, c), axis=3)
    low = mx.tril(mx.ones((c, c), dtype=mx.bool_))
    pair = mx.exp(mx.where(low, cum[..., None] - cum[..., None, :], -mx.inf))
    kb = k * be
    system = (kb @ k.swapaxes(-1, -2)) * pair
    attn = (q @ k.swapaxes(-1, -2)) * pair
    rows = [mx.eye(c)[0] * mx.ones((b, h, n, 1))]                    # inverse, row by row
    for i in range(1, c):
        done = mx.stack(rows, axis=-2)
        rows.append(mx.eye(c)[i] - (system[..., i:i + 1, :i] @ done)[..., 0, :])
    inv = mx.stack(rows, axis=-2)
    new_v = inv @ (v * be)
    kd = inv @ (kb * mx.exp(cum)[..., None])
    q = q * mx.exp(cum)[..., None]
    k = k * mx.exp(cum[..., -1:] - cum)[..., None]
    last = mx.exp(cum[..., -1])
    s = mx.zeros((b, h, k.shape[-1], v.shape[-1]))
    outs = []
    for i in range(n):
        u = new_v[:, :, i] - kd[:, :, i] @ s
        outs.append(q[:, :, i] @ s + attn[:, :, i] @ u)
        s = s * last[:, :, i, None, None] + k[:, :, i].swapaxes(-1, -2) @ u
    return mx.concatenate(outs, axis=2).swapaxes(1, 2)


def main():
    level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                               capture_output=True, text=True, check=False).stdout or 100)
    if level < 15:
        raise SystemExit(f"free memory {level} %: not starting (needs >= 15 %)")
    mx.random.seed(0)
    print(f"free memory {level} %; times in ms")
    for t in [int(a) for a in sys.argv[1:]] or [512]:
        def unit(a):
            return a / mx.linalg.norm(a, axis=-1, keepdims=True)
        q = unit(mx.random.normal((1, t, 16, 128))) * 128 ** -0.5
        k = unit(mx.random.normal((1, t, 16, 128)))
        v = mx.random.normal((1, t, 32, 128))
        decay = mx.random.uniform(0.9, 0.9999, (1, t, 32))
        beta = mx.random.uniform(0, 1, (1, t, 32))
        args = (q, k, v, decay, beta)
        mx.eval(args)
        diff = float(mx.abs(gated_delta(*args)[0] - chunked(*args)).max())
        fwd = ab({"kernel": lambda a=args: gated_delta(*a)[0], "chunked": lambda a=args: chunked(*a)},
                 rounds=6, warm=1)
        every = tuple(range(5))
        gk = mx.grad(lambda *a: gated_delta(*a)[0].square().sum(), argnums=every)
        gc = mx.grad(lambda *a: chunked(*a).square().sum(), argnums=every)
        peaks = {}
        for name, f in (("kernel", gk), ("chunked", gc)):
            mx.clear_cache()
            mx.reset_peak_memory()
            mx.eval(f(*args))
            peaks[name] = mx.get_peak_memory() / 1e6
        bwd = ab({"kernel": lambda a=args: gk(*a), "chunked": lambda a=args: gc(*a)}, rounds=6, warm=1)
        for what, r in (("forward", fwd), ("forward + grad", bwd)):
            print(f"{t} tokens {what:15s} kernel {r['kernel'] / 1e3:7.1f}  chunked {r['chunked'] / 1e3:7.1f}"
                  f"  ({r['chunked'] / r['kernel']:.2f}x)")
        print(f"    max diff {diff:.1e}; peak memory with gradients: kernel {peaks['kernel']:.0f} MB, "
              f"chunked {peaks['chunked']:.0f} MB")


if __name__ == "__main__":
    main()
