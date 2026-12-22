#!/usr/bin/env python3
"""metalgrad ops against the best MLX formulation, not a naive mx chain.

`scripts/bench_ops.py` compares with an unfused chain of mx ops. MLX
also ships fused `mx.fast.rms_norm` / `mx.fast.layer_norm` (with native
backwards) and `mlx.nn.losses.cross_entropy`; this script measures
against those, forward and forward + backward, so each op's default
path can be chosen on evidence.

    uv run python scripts/bench_vs_mlx_fast.py            # default shapes
    uv run python scripts/bench_vs_mlx_fast.py --small    # < 5 s, low memory

Timing: min over ITERS after WARMUP, `mx.eval` inside the timed region.
Run on mains power with the machine otherwise idle; one process, a few
seconds, peak memory about 1 GB at the default shapes.
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import time

import mlx.core as mx
from mlx import nn

from metalgrad.ops import adaln, cross_entropy, group_norm, layer_norm, rms_norm

ITERS, WARMUP = 8, 3


def best_us(fn) -> float:
    for _ in range(WARMUP):
        mx.eval(fn())
    samples = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        mx.eval(fn())
        samples.append(time.perf_counter() - t0)
    return min(samples) * 1e6


def row(name: str, ours, theirs) -> None:
    a, b = best_us(ours), best_us(theirs)
    print(f"| {name:<46} | {a:>9.0f} | {b:>9.0f} | {b / a:>5.2f}x |")


def gn_mlx(x, w, b, G, eps=1e-5):
    s = x.shape
    y = mx.fast.layer_norm(x.reshape(s[:-1] + (G, s[-1] // G)), None, None, eps)
    return y.reshape(s) * w + b


def adaln_mlx(x, scale, shift, eps=1e-5):
    return mx.fast.layer_norm(x, None, None, eps) * (1 + scale[:, None, :]) + shift[:, None, :]


def sq(fn):
    return lambda *a: mx.sum(fn(*a) ** 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--small", action="store_true", help="small shapes (quick, low memory)")
    args = ap.parse_args()

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                          capture_output=True, text=True).stdout.strip()
    mem_gb = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                capture_output=True, text=True).stdout) / 2 ** 30
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    power = "mains" if "AC Power" in power else "battery"
    print(f"{chip}, {mem_gb:.0f} GB, macOS {platform.mac_ver()[0]}, mlx {mx.__version__}, "
          f"{power}, FP32, min of {ITERS}")
    print(f"| {'case':<46} | {'metalgrad':>9} | {'MLX best':>9} | {'ratio':>6} |")
    print(f"|{'-' * 48}|{'-' * 11}|{'-' * 11}|{'-' * 8}|")

    B, T, C = (2, 256, 512) if args.small else (4, 512, 1024)
    x = mx.random.normal((B, T, C))
    w = 1 + 0.1 * mx.random.normal((C,))
    b = 0.1 * mx.random.normal((C,))
    mx.eval(x, w, b)
    shape = f"({B},{T},{C})"

    for impl in ("fast", "metal"):
        row(f"rms_norm[{impl}] fwd {shape}",
            lambda: rms_norm(x, w, impl=impl), lambda: mx.fast.rms_norm(x, w, 1e-6))
        g_o = mx.grad(sq(lambda x, w: rms_norm(x, w, impl=impl)), argnums=(0, 1))
        g_r = mx.grad(sq(lambda x, w: mx.fast.rms_norm(x, w, 1e-6)), argnums=(0, 1))
        row(f"rms_norm[{impl}] fwd+bwd", lambda: g_o(x, w), lambda: g_r(x, w))
        row(f"layer_norm[{impl}] fwd {shape}",
            lambda: layer_norm(x, w, b, impl=impl), lambda: mx.fast.layer_norm(x, w, b, 1e-5))
        g_o = mx.grad(sq(lambda x, w, b: layer_norm(x, w, b, impl=impl)), argnums=(0, 1, 2))
        g_r = mx.grad(sq(lambda x, w, b: mx.fast.layer_norm(x, w, b, 1e-5)), argnums=(0, 1, 2))
        row(f"layer_norm[{impl}] fwd+bwd", lambda: g_o(x, w, b), lambda: g_r(x, w, b))

    G = 8
    row(f"group_norm G={G} fwd {shape}",
        lambda: group_norm(x, w, b, G), lambda: gn_mlx(x, w, b, G))
    g_o = mx.grad(sq(lambda x, w, b: group_norm(x, w, b, G)), argnums=(0, 1, 2))
    g_r = mx.grad(sq(lambda x, w, b: gn_mlx(x, w, b, G)), argnums=(0, 1, 2))
    row(f"group_norm G={G} fwd+bwd", lambda: g_o(x, w, b), lambda: g_r(x, w, b))

    sc = 0.1 * mx.random.normal((B, C))
    sh = 0.1 * mx.random.normal((B, C))
    mx.eval(sc, sh)
    row(f"adaln fwd {shape}", lambda: adaln(x, sc, sh), lambda: adaln_mlx(x, sc, sh))
    g_o = mx.grad(sq(adaln), argnums=(0, 1, 2))
    g_r = mx.grad(sq(adaln_mlx), argnums=(0, 1, 2))
    row("adaln fwd+bwd", lambda: g_o(x, sc, sh), lambda: g_r(x, sc, sh))
    x = None        # free it before the logits

    N, V = (256, 8000) if args.small else (1024, 32000)
    logits = mx.random.normal((N, V))
    labels = mx.random.randint(0, V, (N,)).astype(mx.int32)
    padded = mx.where(mx.arange(N) % 4 == 0, -100, labels)
    safe = mx.where(padded < 0, 0, padded)
    keep = (padded >= 0).astype(mx.float32)
    mx.eval(logits, labels, padded, safe, keep)
    shape = f"({N},{V})"

    def ref_masked(lg, ls=0.0):
        per = nn.losses.cross_entropy(lg, safe, label_smoothing=ls, reduction="none")
        return mx.sum(per * keep) / mx.sum(keep)

    cases = [
        ("cross_entropy", lambda lg: cross_entropy(lg, labels),
         lambda lg: nn.losses.cross_entropy(lg, labels, reduction="mean")),
        ("cross_entropy ls=0.1",
         lambda lg: cross_entropy(lg, labels, label_smoothing=0.1),
         lambda lg: nn.losses.cross_entropy(lg, labels, label_smoothing=0.1, reduction="mean")),
        ("cross_entropy ignore_index",
         lambda lg: cross_entropy(lg, padded, ignore_index=-100), ref_masked),
        ("cross_entropy ignore_index ls=0.1",
         lambda lg: cross_entropy(lg, padded, ignore_index=-100, label_smoothing=0.1),
         lambda lg: ref_masked(lg, 0.1)),
    ]
    for name, ours, theirs in cases:
        row(f"{name} fwd {shape}", lambda: ours(logits), lambda: theirs(logits))
        g_o, g_r = mx.grad(ours), mx.grad(theirs)
        row(f"{name} fwd+bwd", lambda: g_o(logits), lambda: g_r(logits))


if __name__ == "__main__":
    main()
