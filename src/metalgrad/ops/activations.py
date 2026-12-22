"""GLU-variant activations: SwiGLU, GeGLU, SquaredReLU.

These ops show up in modern transformer FFNs (Llama, Mixtral use
SwiGLU; PaLM uses SwiGLU; SquaredReLU appears in Primer / DeepMind
work). They are pure elementwise but combine 2-3 ops that mx executes
as separate graph nodes. Even a single fused kernel saves a memory
pass.

v0.0.1 wraps mx ops with explicit VJP. v0.0.2 forwards stay mx-backed
— elementwise fusion in MLX's lazy graph already amortises most of
the benefit. A real win would require sticking them right onto the
matmul epilogue, which is matmul's job, not the activation's.

API:
    SwiGLU(a, b) = silu(a) * b
    GeGLU(a, b) = gelu(a) * b
    SquaredReLU(x) = max(x, 0) ** 2

The Llama-style FFN block is
    out = down_proj(SwiGLU(gate_proj(x), up_proj(x)))
— we provide the activation here; matmuls go through
`metalgrad.ops.matmul` separately.
"""
from __future__ import annotations

import mlx.core as mx

from metalgrad.differentiable import differentiable

# Empirically, `mx.compile` on an elementwise op chain delivers ~2x
# over unfused mx and beats a hand-rolled `mx.fast.metal_kernel` (which
# pays extra wrapper overhead). For pure elementwise, MLX's own fusion
# is the right tool — we just need to wrap it in @differentiable so
# the user gets autograd plus the fused forward.


# ─── gated units: kernels for use under mx.grad ─────────────────────────────
#
# Inside `mx.grad` / `mx.value_and_grad` MLX runs an `mx.compile`d function
# uncompiled (it is fused only if the whole training step is compiled), so
# a compiled backward there is a chain of separate elementwise kernels. A
# Metal kernel is one dispatch either way.

_UNIT = {
    "swiglu": """
        float s = 1.0f / (1.0f + exp(-x));
        float f = s * x;
        float df = s * (1.0f + x * (1.0f - s));
    """,
    "geglu": """
        // Metal's tanh overflows to NaN for large arguments; it is 1 long before 20
        float t = tanh(clamp(0.7978845608f * x * (1.0f + 0.044715f * x * x), -20.0f, 20.0f));
        float f = 0.5f * x * (1.0f + t);
        float df = 0.5f * (1.0f + t)
                 + 0.5f * x * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * x * x);
    """,
}
_unit_kernels: dict = {}


def _unit_grad(name, a, b, gy):
    """(gy * b * f'(a), gy * f(a)) in one kernel."""
    if name not in _unit_kernels:
        _unit_kernels[name] = mx.fast.metal_kernel(
            name=f"metalgrad_{name}_vjp", input_names=["a", "b", "gy"], output_names=["ga", "gb"],
            source="uint i = thread_position_in_grid.x;\nfloat x = float(a[i]);\n" + _UNIT[name]
            + "float g = float(gy[i]);\nga[i] = T(g * float(b[i]) * df);\ngb[i] = T(g * f);\n")
    return _unit_kernels[name](
        inputs=[a, b, gy], template=[("T", a.dtype)], grid=(a.size, 1, 1),
        threadgroup=(min(a.size, 256), 1, 1), output_shapes=[a.shape, a.shape],
        output_dtypes=[a.dtype, a.dtype])


def _plain(a, b):
    """The kernels take two arrays of one shape and dtype."""
    return a.shape == b.shape and a.dtype == b.dtype and a.size > 0


# ─── SwiGLU ──────────────────────────────────────────────────────────────────

@mx.compile
def _swiglu_fused(a, b):
    return (a * mx.sigmoid(a)) * b


@differentiable
def _swiglu_inner(a, b):
    return _swiglu_fused(a, b)


@_swiglu_inner.vjp
def _swiglu_vjp(primals, cotangent, output):
    return _unit_grad("swiglu", *primals, cotangent)


def swiglu(a: mx.array, b: mx.array) -> mx.array:
    """SwiGLU activation: silu(a) * b. Used between FFN matmuls in
    Llama, Mixtral, PaLM-style transformers. ~2× over unfused mx."""
    return _swiglu_inner(a, b) if _plain(a, b) else _swiglu_fused(a, b)


# ─── GeGLU ───────────────────────────────────────────────────────────────────

def _gelu(x):
    return 0.5 * x * (1 + mx.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


@mx.compile
def _geglu_fused(a, b):
    return _gelu(a) * b


@differentiable
def _geglu_inner(a, b):
    return _geglu_fused(a, b)


@_geglu_inner.vjp
def _geglu_vjp(primals, cotangent, output):
    return _unit_grad("geglu", *primals, cotangent)


def geglu(a: mx.array, b: mx.array) -> mx.array:
    """GeGLU activation: gelu(a) * b."""
    return _geglu_inner(a, b) if _plain(a, b) else _geglu_fused(a, b)


# ─── SquaredReLU ─────────────────────────────────────────────────────────────

@mx.compile
def _squared_relu_fused(x):
    r = mx.maximum(x, 0)
    return r * r


@differentiable
def _squared_relu_inner(x):
    return _squared_relu_fused(x)


@_squared_relu_inner.vjp
def _squared_relu_vjp(primals, cotangent, output):
    x = primals if isinstance(primals, mx.array) else primals[0]
    gy = cotangent
    return gy * 2.0 * mx.maximum(x, 0)


def squared_relu(x: mx.array) -> mx.array:
    """Squared ReLU: max(x, 0) ** 2. Used in Primer-style transformers
    (DeepMind 2021)."""
    return _squared_relu_inner(x)


# ─── Log-sigmoid ────────────────────────────────────────────────────────────

@mx.compile
def _log_sigmoid_fused(x):
    # log(sigmoid(x)) = x - softplus(x) = -softplus(-x)
    # Numerically stable: avoids exp overflow for large positive x.
    return -mx.logaddexp(mx.zeros_like(x), -x)


@differentiable
def _log_sigmoid_inner(x):
    return _log_sigmoid_fused(x)


@_log_sigmoid_inner.vjp
def _log_sigmoid_vjp(primals, cotangent, output):
    x = primals if isinstance(primals, mx.array) else primals[0]
    gy = cotangent
    # d/dx log(sigmoid(x)) = 1 - sigmoid(x) = sigmoid(-x)
    return gy * mx.sigmoid(-x)


def log_sigmoid(x: mx.array) -> mx.array:
    """Numerically stable log-sigmoid: log(sigmoid(x)) = -softplus(-x).
    Used in DPO loss computation."""
    return _log_sigmoid_inner(x)


__all__ = ["geglu", "log_sigmoid", "squared_relu", "swiglu"]
