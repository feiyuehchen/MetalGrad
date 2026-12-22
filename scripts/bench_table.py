#!/usr/bin/env python3
"""Every row of the README op table: metalgrad against the unfused chain
of MLX ops, and against MLX's own fused op where there is one.

Variants of one case are interleaved, min of 15 after 3 warm-ups. `ref`
says which formulation the ratio is against. Arguments select rows
by prefix; all of them take well under a minute.
"""
from __future__ import annotations

import math
import sys

import mlx.core as mx
from bench_topk_ngram import ab

from metalgrad import ops


def rms_chain(x, w, eps=1e-6):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w


def ln_chain(x, eps=1e-5):
    d = x - mx.mean(x, axis=-1, keepdims=True)
    return d * mx.rsqrt(mx.mean(d * d, axis=-1, keepdims=True) + eps)


def gn_chain(x, w, b, g, eps=1e-5):
    return ln_chain(x.reshape(*x.shape[:-1], g, -1), eps).reshape(x.shape) * w + b


def ce_chain(z, y):
    return mx.mean(mx.logsumexp(z, axis=-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0])


def kl_chain(p, q):
    lp = p - mx.logsumexp(p, axis=-1, keepdims=True)
    lq = q - mx.logsumexp(q, axis=-1, keepdims=True)
    return mx.mean(mx.sum(mx.exp(lq) * (lq - lp), axis=-1))


def smooth_l1_chain(p, t, beta):
    d = mx.abs(p - t)
    return mx.mean(0.5 * d * d) if beta == 0 else mx.mean(mx.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta))


def cosine_chain(a, b):
    n = mx.sqrt((a * a).sum(-1)) * mx.sqrt((b * b).sum(-1))
    return 1 - mx.mean((a * b).sum(-1) / mx.maximum(n, 1e-12))


def gelu_chain(x):
    return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))


def adamw_chain(p, g, m, v, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.01, t=10):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return p - lr * (mh / (mx.sqrt(vh) + eps) + wd * p), m, v


def clip_chain(gs, limit):
    norm = mx.sqrt(sum((g * g).sum() for g in gs))
    return [g * mx.minimum(limit / (norm + 1e-6), 1.0) for g in gs]


def row(name, ref, ours, chain, fast=None):
    if len(sys.argv) > 1 and not any(name.startswith(a) for a in sys.argv[1:]):
        return
    fns = {"ours": ours, "chain": chain} | ({"fast": fast} if fast else {})
    r = ab(fns, rounds=15)
    tail = f"  mx fused {r['fast']:7.0f}  {r['fast'] / r['ours']:5.2f}x" if fast else ""
    print(f"{name:32s} {ref:8s} ours {r['ours']:7.0f}  chain {r['chain']:7.0f}  "
          f"{r['chain'] / r['ours']:5.2f}x{tail}")


def main():
    mx.random.seed(0)
    n = mx.random.normal
    x, w, b = n((4, 512, 1024)), n((1024,)), n((1024,))
    a1, a2 = n((4, 512, 2048)), n((4, 512, 2048))
    z, z2, y = n((1024, 32000)), n((1024, 32000)), mx.random.randint(0, 32000, (1024,))
    s, t = n((4, 1024)), n((4, 1024))
    p, g, m, v = n((4096, 1024)), n((4096, 1024)), n((4096, 1024)), n((4096, 1024)) ** 2
    mx.eval(x, w, b, a1, a2, z, z2, y, s, t, p, g, m, v)
    fl = mx.fast
    print("times in us; ratio > 1 means metalgrad is faster\n")
    row("rms_norm metal", "fwd", lambda: ops.rms_norm(x, w, impl="metal"), lambda: rms_chain(x, w),
        lambda: fl.rms_norm(x, w, 1e-6))
    row("layer_norm metal", "fwd", lambda: ops.layer_norm(x, w, b, impl="metal"),
        lambda: ln_chain(x) * w + b, lambda: fl.layer_norm(x, w, b, 1e-5))
    row("group_norm G=8", "fwd", lambda: ops.group_norm(x, w, b, 8), lambda: gn_chain(x, w, b, 8))
    row("adaln", "fwd", lambda: ops.adaln(x, s, t), lambda: ln_chain(x) * (1 + s[:, None]) + t[:, None])

    def pair(name, f, f_ref, *args, argnums=0):
        row(name, "fwd", lambda: f(*args), lambda: f_ref(*args))

        def total(h):
            return mx.value_and_grad(lambda *q: mx.sum(h(*q)), argnums=argnums)
        gf, gr = total(f), total(f_ref)
        row(name, "fwd+bwd", lambda: gf(*args), lambda: gr(*args))

    pair("swiglu", ops.swiglu, lambda a, c: a * mx.sigmoid(a) * c, a1, a2, argnums=(0, 1))
    pair("geglu", ops.geglu, lambda a, c: gelu_chain(a) * c, a1, a2, argnums=(0, 1))
    pair("squared_relu", ops.squared_relu, lambda a: mx.maximum(a, 0) ** 2, a1)
    pair("cross_entropy", ops.cross_entropy, ce_chain, z, y)
    pair("kl_div_logits", ops.kl_div_logits, kl_chain, z, z2)
    pair("mse", ops.mse, lambda q, r: mx.mean((q - r) ** 2), a1, a2)
    pair("l1_loss", ops.l1_loss, lambda q, r: mx.mean(mx.abs(q - r)), a1, a2)
    for beta in (1.0, 0.0):
        pair(f"smooth_l1_loss beta={beta:g}", lambda q, r, be=beta: ops.smooth_l1_loss(q, r, be),
             lambda q, r, be=beta: smooth_l1_chain(q, r, be), a1, a2)
    pair("cosine_loss", ops.cosine_loss, cosine_chain, a1, a2)
    pair("l2_normalize", ops.l2_normalize,
         lambda q: q / mx.maximum(mx.sqrt((q * q).sum(-1, keepdims=True)), 1e-12), a1)
    row("adamw_step", "step", lambda: ops.adamw_step(p, g, m, v, lr=1e-3, weight_decay=0.01, step=10),
        lambda: adamw_chain(p, g, m, v))
    row("ema_update", "step", lambda: ops.ema_update(m, p), lambda: 0.999 * m + 0.001 * p)
    grads = [p, g, m]
    row("clip_grad_norm", "step", lambda: ops.clip_grad_norm(grads, 1.0), lambda: clip_chain(grads, 1.0))


if __name__ == "__main__":
    main()
