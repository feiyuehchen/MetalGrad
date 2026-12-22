"""Norm kernels (`impl="metal"`) at growing sizes, against the unfused mx
chain and against `mx.fast`. Interleaved, min of 15; times in us. The
bandwidth column is data read plus written over the kernel's time.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
from bench_topk_ngram import ab

from metalgrad.ops import layer_norm, rms_norm

SHAPES = [
    (4, 512, 1024),
    (8, 512, 2048),
    (4, 2048, 2048),
    (8, 1024, 4096),
]


def mx_rms(x, w, eps=1e-3):
    s = mx.mean(x * x, axis=-1, keepdims=True) + eps
    return x * mx.rsqrt(s) * w


def mx_ln(x, w, b, eps=1e-5):
    m = mx.mean(x, axis=-1, keepdims=True)
    v = mx.mean((x - m) * (x - m), axis=-1, keepdims=True)
    return (x - m) * mx.rsqrt(v + eps) * w + b


def main():
    rng = np.random.default_rng(0)
    for shape in SHAPES:
        B, T, C = shape
        x = mx.array(rng.standard_normal(shape).astype(np.float32) * 0.3)
        w = mx.array((1.0 + 0.1 * rng.standard_normal(C)).astype(np.float32))
        b = mx.array(0.05 * rng.standard_normal(C).astype(np.float32))
        mx.eval(x, w, b)

        gb = 2 * B * T * C * 4 / 1e9
        for name, ours, chain, fast in (
            ("rms_norm", lambda: rms_norm(x, w, 1e-3, impl="metal"), lambda: mx_rms(x, w),
             lambda: mx.fast.rms_norm(x, w, 1e-3)),
            ("layer_norm", lambda: layer_norm(x, w, b, 1e-5, impl="metal"), lambda: mx_ln(x, w, b),
             lambda: mx.fast.layer_norm(x, w, b, 1e-5))):
            r = ab({"kernel": ours, "chain": chain, "mx.fast": fast}, rounds=15)
            print(f"{shape!s:<16} {name:<11}" + "".join(f"{k} {v:6.0f}  " for k, v in r.items())
                  + f"chain/kernel {r['chain'] / r['kernel']:.2f}x  mx.fast/kernel "
                  f"{r['mx.fast'] / r['kernel']:.2f}x  {gb / (r['kernel'] * 1e-6):.0f} GB/s")


if __name__ == "__main__":
    main()
