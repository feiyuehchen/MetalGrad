"""Gated delta rule: the recurrence of Gated DeltaNet linear attention
(Qwen3-Next, Qwen3.5 and Qwen4 ``linear_attention`` layers).

Per head, a (K, V) state is decayed, corrected towards the current value
and read by the current query, one token after another::

    S  = decay_t * S
    S += k_t  (beta_t * (v_t - k_t' S))
    o_t = q_t' S

Token by token in MLX ops this is T graph steps; the usual fast form
(chunks of 64 and a triangular solve per chunk) needs a solver MLX has
on the CPU only. The columns of S never interact, though: given q, k,
decay and beta, column j of the output depends on column j of the value
alone. So the kernel gives every (head, value column) its own GPU thread,
which keeps its K numbers in registers and walks through time.

The backward is a second kernel, the adjoint recurrence run backwards in
time. It needs every intermediate state; it stores one every
``CHECKPOINT`` steps and recomputes the steps in between, so memory is
T / CHECKPOINT states instead of T. Gradients of q, k, decay and beta
are sums over the value columns, reduced with SIMD-group sums.

API:
    out, state = gated_delta(q, k, v, decay, beta, state=None)

    q, k   (B, T, Hk, K)     v (B, T, Hv, V)     Hv a multiple of Hk
    decay  (B, T, Hv) in [0, 1]     beta (B, T, Hv)
    out    (B, T, Hv, V)     state (B, Hv, K, V), pass it on to continue

q, k are used as given: normalise and scale them first (`l2_normalize`).
"""
from __future__ import annotations

import mlx.core as mx

from metalgrad.differentiable import differentiable

CHECKPOINT = 16

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# thread (column j of V, head n of B * Hv); q and k are shared by REP heads
_FWD_SRC = """
    uint j = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    if (j >= (uint)V || n >= (uint)N) return;
    uint b = n / (uint)HV;
    uint nk = b * (uint)HK + (n % (uint)HV) / (uint)REP;
    const device float4* qp = (const device float4*)q + nk * (uint)T * (uint)K4;
    const device float4* kp = (const device float4*)k + nk * (uint)T * (uint)K4;
    const device float4* s0 = (const device float4*)state + (n * (uint)V + j) * (uint)K4;
    float4 s[K4];
    for (uint i = 0u; i < (uint)K4; ++i) s[i] = s0[i];
    for (uint t = 0u; t < (uint)T; ++t) {
        float d = decay[n * (uint)T + t];
        float m = 0.0f;
        for (uint i = 0u; i < (uint)K4; ++i) { s[i] *= d; m += dot(s[i], kp[t * (uint)K4 + i]); }
        float delta = beta[n * (uint)T + t] * (v[(n * (uint)T + t) * (uint)V + j] - m);
        float o = 0.0f;
        for (uint i = 0u; i < (uint)K4; ++i) {
            s[i] += kp[t * (uint)K4 + i] * delta;
            o += dot(s[i], qp[t * (uint)K4 + i]);
        }
        out[(n * (uint)T + t) * (uint)V + j] = o;
    }
    device float4* s1 = (device float4*)last + (n * (uint)V + j) * (uint)K4;
    for (uint i = 0u; i < (uint)K4; ++i) s1[i] = s[i];
"""

# As above, then the adjoint. gq / gk / gd / gb are partial sums over the
# 32 columns of one SIMD group; MLX adds the SIMD groups up afterwards.
# Lanes past V run with zeros so that every simd_sum sees the whole group.
_BWD_SRC = """
    uint j = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint g = j / 32u;
    bool on = j < (uint)V;
    bool first = (j % 32u) == 0u;
    uint b = n / (uint)HV;
    uint nk = b * (uint)HK + (n % (uint)HV) / (uint)REP;
    const device float4* qp = (const device float4*)q + nk * (uint)T * (uint)K4;
    const device float4* kp = (const device float4*)k + nk * (uint)T * (uint)K4;
    device float4* ck = (device float4*)ckpt + (n * (uint)COLS + j) * (uint)NC * (uint)K4;
    uint col = on ? (n * (uint)V + j) * (uint)K4 : 0u;

    float4 s[K4];
    for (uint i = 0u; i < (uint)K4; ++i) s[i] = on ? ((const device float4*)state)[col + i] : float4(0.0f);
    for (uint t = 0u; t < (uint)T; ++t) {
        if (t % (uint)C == 0u) for (uint i = 0u; i < (uint)K4; ++i) ck[(t / (uint)C) * (uint)K4 + i] = s[i];
        float d = decay[n * (uint)T + t];
        float m = 0.0f;
        for (uint i = 0u; i < (uint)K4; ++i) { s[i] *= d; m += dot(s[i], kp[t * (uint)K4 + i]); }
        float vt = on ? v[(n * (uint)T + t) * (uint)V + j] : 0.0f;
        float delta = beta[n * (uint)T + t] * (vt - m);
        for (uint i = 0u; i < (uint)K4; ++i) s[i] += kp[t * (uint)K4 + i] * delta;
    }

    float4 lam[K4];                              // gradient of the state after step t
    for (uint i = 0u; i < (uint)K4; ++i) lam[i] = on ? ((const device float4*)cs)[col + i] : float4(0.0f);
    float4 h[C][K4];                             // state before each step of the current chunk
    for (int c = (int)NC - 1; c >= 0; --c) {
        uint t0 = (uint)c * (uint)C;
        uint len = min((uint)C, (uint)T - t0);
        for (uint i = 0u; i < (uint)K4; ++i) h[0][i] = ck[(uint)c * (uint)K4 + i];
        for (uint r = 0u; r + 1u < len; ++r) {
            uint t = t0 + r;
            float d = decay[n * (uint)T + t];
            float m = 0.0f;
            for (uint i = 0u; i < (uint)K4; ++i) { h[r + 1u][i] = h[r][i] * d; m += dot(h[r + 1u][i], kp[t * (uint)K4 + i]); }
            float vt = on ? v[(n * (uint)T + t) * (uint)V + j] : 0.0f;
            float delta = beta[n * (uint)T + t] * (vt - m);
            for (uint i = 0u; i < (uint)K4; ++i) h[r + 1u][i] += kp[t * (uint)K4 + i] * delta;
        }
        for (int r = (int)len - 1; r >= 0; --r) {
            uint t = t0 + (uint)r;
            uint nt = n * (uint)T + t;
            float d = decay[nt], be = beta[nt];
            float co = on ? cot[nt * (uint)V + j] : 0.0f;
            float vt = on ? v[nt * (uint)V + j] : 0.0f;
            float m = 0.0f, dbar = 0.0f;
            for (uint i = 0u; i < (uint)K4; ++i) {
                float4 kk = kp[t * (uint)K4 + i];
                lam[i] += qp[t * (uint)K4 + i] * co;
                m += dot(h[r][i], kk);
                dbar += dot(lam[i], kk);
            }
            m *= d;
            float e = vt - m;
            float delta = be * e;
            float mbar = -be * dbar;
            float gdt = 0.0f;
            uint o = (nt * (uint)G + g) * (uint)K4;
            for (uint i = 0u; i < (uint)K4; ++i) {
                float4 kk = kp[t * (uint)K4 + i];
                float4 sp = h[r][i] * d;
                float4 a = simd_sum((sp + kk * delta) * co);
                float4 z = simd_sum(lam[i] * delta + sp * mbar);
                if (first) { ((device float4*)gq)[o + i] = a; ((device float4*)gk)[o + i] = z; }
                lam[i] += kk * mbar;
                gdt += dot(lam[i], h[r][i]);
                lam[i] *= d;
            }
            float gds = simd_sum(gdt), gbs = simd_sum(dbar * e);
            if (first) { gd[nt * (uint)G + g] = gds; gb[nt * (uint)G + g] = gbs; }
            if (on) gv[nt * (uint)V + j] = be * dbar;
        }
    }
    if (on) for (uint i = 0u; i < (uint)K4; ++i) ((device float4*)gs)[col + i] = lam[i];
"""

_kernels: dict = {}


def _kernel(kind: str):
    if kind not in _kernels:
        names = ["q", "k", "v", "decay", "beta", "state"]
        if kind == "fwd":
            _kernels[kind] = mx.fast.metal_kernel(
                name="metalgrad_gated_delta", input_names=names,
                output_names=["out", "last"], source=_FWD_SRC, header=_HEADER)
        else:
            _kernels[kind] = mx.fast.metal_kernel(
                name="metalgrad_gated_delta_vjp", input_names=names + ["cot", "cs"],
                output_names=["gq", "gk", "gv", "gd", "gb", "gs", "ckpt"],
                source=_BWD_SRC, header=_HEADER)
    return _kernels[kind]


# Kernel layouts: q, k (B*Hk, T, K)   v (B*Hv, T, V)   decay, beta (B*Hv, T)
# state (B*Hv, V, K); K a multiple of 4; everything float32.

def _forward(q, k, v, decay, beta, state, hk):
    n, t, vd = v.shape
    kd = q.shape[-1]
    hv = n // (q.shape[0] // hk)
    return _kernel("fwd")(
        inputs=[q, k, v, decay, beta, state],
        template=[("N", n), ("T", t), ("V", vd), ("K4", kd // 4), ("HV", hv), ("HK", hk),
                  ("REP", hv // hk)],
        grid=(vd, n, 1), threadgroup=(min(vd, 32), 1, 1),
        output_shapes=[(n, t, vd), (n, vd, kd)], output_dtypes=[mx.float32, mx.float32])


def _backward(q, k, v, decay, beta, state, cot, cs, hk):
    n, t, vd = v.shape
    kd = q.shape[-1]
    b = q.shape[0] // hk
    hv = n // b
    groups = (vd + 31) // 32
    nc = (t + CHECKPOINT - 1) // CHECKPOINT
    f = mx.float32
    gq, gk, gv, gd, gb, gs, _ = _kernel("bwd")(
        inputs=[q, k, v, decay, beta, state, cot, cs],
        template=[("N", n), ("T", t), ("V", vd), ("K4", kd // 4), ("HV", hv), ("HK", hk),
                  ("REP", hv // hk), ("G", groups), ("COLS", groups * 32),
                  ("C", CHECKPOINT), ("NC", nc)],
        grid=(groups * 32, n, 1), threadgroup=(32, 1, 1),
        output_shapes=[(n, t, groups, kd), (n, t, groups, kd), (n, t, vd), (n, t, groups),
                       (n, t, groups), (n, vd, kd), (n, groups * 32, nc, kd)],
        output_dtypes=[f] * 7)

    def per_key_head(g):
        return g.sum(axis=2).reshape(b, hk, hv // hk, t, kd).sum(axis=2).reshape(b * hk, t, kd)

    return per_key_head(gq), per_key_head(gk), gv, gd.sum(axis=-1), gb.sum(axis=-1), gs


def _run_metal(q, k, v, decay, beta, state, hk):
    @differentiable
    def op(q, k, v, decay, beta, state):
        return tuple(_forward(q, k, v, decay, beta, state, hk))

    @op.vjp
    def _(primals, cotangents, outputs):
        return _backward(*primals, cotangents[0], cotangents[1], hk)

    return op(q, k, v, decay, beta, state)


def _run_mx(q, k, v, decay, beta, state, hk):
    """The definition, one token at a time in MLX ops."""
    rep = v.shape[0] // q.shape[0]
    b = q.shape[0] // hk
    if rep > 1:
        def spread(a):
            return mx.repeat(a.reshape(b, hk, *a.shape[1:]), rep, axis=1).reshape(-1, *a.shape[1:])
        q, k = spread(q), spread(k)
    outs = []
    for t in range(v.shape[1]):
        state = state * decay[:, t, None, None]
        kt = k[:, t, :, None]
        delta = beta[:, t, None] * (v[:, t] - (state @ kt)[..., 0])
        state = state + delta[..., None] * k[:, t, None, :]
        outs.append((state @ q[:, t, :, None])[..., 0])
    return mx.stack(outs, axis=1), state


def gated_delta(q: mx.array, k: mx.array, v: mx.array, decay: mx.array, beta: mx.array,
                state: mx.array | None = None, *,
                impl: str = "metal") -> tuple[mx.array, mx.array]:
    """Run the recurrence; shapes in the module docstring. Computed in
    float32; ``out`` comes back in the dtype of ``v``, the state in
    float32. Differentiable in every argument, the state included.
    impl="mx" is the token-by-token definition in MLX ops (reference)."""
    if impl not in ("metal", "mx"):
        raise ValueError(f"impl must be 'metal' or 'mx', got {impl!r}")
    b, t, hk, kd = q.shape
    hv, vd = v.shape[2:]
    if hv % hk:
        raise ValueError(f"{hv} value heads are not a multiple of {hk} key heads")
    f = mx.float32
    pad = -kd % 4

    def heads_first(a):
        a = a.astype(f).swapaxes(1, 2).reshape(b * a.shape[2], t, *a.shape[3:])
        return a

    q_, k_ = heads_first(q), heads_first(k)
    if state is None:
        s = mx.zeros((b * hv, vd, kd), dtype=f)
    else:
        s = state.astype(f).swapaxes(2, 3).reshape(b * hv, vd, kd)
    if pad:
        q_, k_, s = (mx.pad(a, [(0, 0), (0, 0), (0, pad)]) for a in (q_, k_, s))
    run = _run_metal if impl == "metal" else _run_mx
    out, last = run(q_, k_, heads_first(v), heads_first(decay), heads_first(beta), s, hk)
    out = out.reshape(b, hv, t, vd).swapaxes(1, 2).astype(v.dtype)
    return out, last[..., :kd].reshape(b, hv, vd, kd).swapaxes(2, 3)


__all__ = ["gated_delta"]
