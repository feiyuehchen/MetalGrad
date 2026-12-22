#!/usr/bin/env python3
"""MoE expert dispatch with Qwen4-35B-A3B's routing (256 experts, 8 per
token), fp16, random routing.

    python scripts/bench_moe.py [--hidden 1024] [--experts 256] [tokens ...]

The default width is half of Qwen4's (hidden 1024, expert width 256:
0.4 GB of expert weights) so the run fits beside a desktop in use;
`--hidden 2048` is the real layer (1.6 GB). `--hidden 2048 --experts 64`
with a quarter of the tokens keeps the real width and the real load per
expert in 0.4 GB. The script refuses to start when macOS reports less
than 15 % free memory.

Variants timed interleaved, min of 10 after 2 warm-ups:
  bucket  `moe_dispatch`: pairs bucketed by expert, two batched matmuls
  loop    one pair of matmuls per expert that was hit (what the reference
          implementation does), token lists planned on the CPU
"""
from __future__ import annotations

import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from metalgrad.ops import moe_dispatch, topk_router
from metalgrad.ops.moe import bucket_plan

E, K = 256, 8
H, I = 1024, 256


def loop_dispatch(x, idx, w, gate_up, down):
    idx_np = np.array(idx)
    out = mx.zeros_like(x)
    for e in np.unique(idx_np):
        tok, pos = np.nonzero(idx_np == e)
        tok_mx = mx.array(tok)
        hid = x[tok_mx] @ gate_up[int(e)].T
        y = (nn.silu(hid[:, :I]) * hid[:, I:]) @ down[int(e)].T
        out = out.at[tok_mx].add(y * w[tok_mx, mx.array(pos)][:, None].astype(y.dtype))
    return out


def ab(fns, rounds=10, warm=2):
    for f in fns.values():
        for _ in range(warm):
            mx.eval(f())
    best = {k: float("inf") for k in fns}
    for _ in range(rounds):
        for k, f in fns.items():
            t0 = time.perf_counter()
            mx.eval(f())
            best[k] = min(best[k], time.perf_counter() - t0)
    return {k: v * 1e3 for k, v in best.items()}


def main():
    global H, I
    args = sys.argv[1:]
    if "--hidden" in args:
        at = args.index("--hidden")
        H = int(args[at + 1]); I = H // 4
        del args[at:at + 2]
    if "--experts" in args:
        global E
        at = args.index("--experts")
        E = int(args[at + 1])
        del args[at:at + 2]
    tokens = [int(a) for a in args] or [512]
    level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                               capture_output=True, text=True).stdout or 100)
    if level < 15:
        raise SystemExit(f"free memory {level} %: not starting (needs >= 15 %)")
    print(f"hidden {H}, expert width {I}, {E} experts, free memory {level} %")
    mx.random.seed(0)
    gate_up = (mx.random.normal((E, 2 * I, H)) * 0.02).astype(mx.float16)
    down = (mx.random.normal((E, H, I)) * 0.02).astype(mx.float16)
    mx.eval(gate_up, down)
    print("times in milliseconds")
    for r in tokens:
        x = mx.random.normal((r, H)).astype(mx.float16)
        w, idx = topk_router(mx.random.normal((r, E)), K, norm=True)
        w = w.astype(mx.float16)
        mx.eval(x, w, idx)
        _, cap = bucket_plan(idx, E)
        a = moe_dispatch(x, idx, w, gate_up, down)
        b = loop_dispatch(x, idx, w, gate_up, down)
        diff = float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
        fwd = ab({"bucket": lambda: moe_dispatch(x, idx, w, gate_up, down),
                  "loop": lambda: loop_dispatch(x, idx, w, gate_up, down)})
        gb = mx.grad(lambda x: mx.sum(moe_dispatch(x, idx, w, gate_up, down).astype(mx.float32)))
        gl = mx.grad(lambda x: mx.sum(loop_dispatch(x, idx, w, gate_up, down).astype(mx.float32)))
        bwd = ab({"bucket": lambda: gb(x), "loop": lambda: gl(x)}, rounds=6)
        print(f"{r} tokens: {r * K} pairs, bucket capacity {cap} "
              f"(padded work {E * cap / (r * K):.2f}x), bucket vs loop max diff {diff:.1e}")
        print(f"    forward             bucket {fwd['bucket']:.1f}  loop {fwd['loop']:.1f}  "
              f"({fwd['loop'] / fwd['bucket']:.2f}x)")
        print(f"    forward + grad to x bucket {bwd['bucket']:.1f}  loop {bwd['loop']:.1f}  "
              f"({bwd['loop'] / bwd['bucket']:.2f}x)")


if __name__ == "__main__":
    main()
