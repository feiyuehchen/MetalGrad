"""Adaptive LayerNorm — the DiT / FCDM modulation primitive.

For each token (DiT) or pixel (FCDM):

    y = norm_no_affine(x) * (1 + scale[batch, channel])
                          + shift[batch, channel]

`norm_no_affine` is LayerNorm without learnable γ/β — we get those
from `(scale, shift)` instead, conditioned on the diffusion timestep
or class label. `scale` and `shift` are produced once per batch by a
small MLP and broadcast across the spatial (T or H*W) axis.

mx composition has the chain materialise intermediate `(x - mean) /
sigma` and `(1 + scale[:, None, ...] * norm)` tensors — both full-
sized. The fused kernel below extends our layer_norm pattern with the
modulation, reading x once and writing y once.

Two layout conventions:
  - Sequence:  x (B, T, C), scale/shift (B, C). Modulation broadcasts over T.
  - 2-D image: x (B, H, W, C), scale/shift (B, C). Modulation broadcasts over (H, W).

The kernel handles both by treating x as (B, R, C) where R = product of
all spatial axes.

Backward: `mx.vjp` of the same function written on `mx.fast.layer_norm`
(affineless) plus the modulation, whose VJP is native. Forward +
backward then costs the same as composing mx.fast ops, and the forward
alone keeps the kernel's 2.2x. Shapes with C % 32 != 0 use that
formulation for the forward too.

API:
    y = adaln(x, scale, shift, eps=1e-5)
"""
from __future__ import annotations

import mlx.core as mx

from metalgrad.differentiable import differentiable


_ADALN_FWD_SRC = """
    // Each TG = one SIMD (32 threads), one row of x (length C).
    // x is logically (B, R, C); row index r in [0, B*R). batch = r / R.
    // scale, shift: (B, C). C must be divisible by 32.
    //
    // Striped float-load layout — see rms_norm/layer_norm for rationale.
    uint row = thread_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    if (row >= N_ROWS) return;

    constexpr int N_ITERS = (int)C / 32;
    uint row_base = row * (uint)C;
    uint batch_idx = row / (uint)R;
    uint scale_base = batch_idx * (uint)C;
    float eps = eps_arr[0];

    // Load x into registers, sum.
    float xs[N_ITERS];
    float lane_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < N_ITERS; ++i) {
        uint cidx = (uint)(i * 32) + lane;
        float v = float(x[row_base + cidx]);
        xs[i] = v;
        lane_sum += v;
    }
    float mean = simd_sum(lane_sum) / float(C);

    // Variance.
    float lane_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < N_ITERS; ++i) {
        float d = xs[i] - mean;
        lane_sq = fma(d, d, lane_sq);
    }
    float inv = rsqrt(simd_sum(lane_sq) / float(C) + eps);

    // Write y = norm * (1 + scale[batch, c]) + shift[batch, c]. Cast to T
    // explicitly so BF16/FP16 outputs work (Metal won't implicitly
    // convert float -> bfloat16_t on store).
    #pragma clang loop unroll(full)
    for (int i = 0; i < N_ITERS; ++i) {
        uint cidx = (uint)(i * 32) + lane;
        float sc = float(scale[scale_base + cidx]);
        float sh = float(shift[scale_base + cidx]);
        float result = (xs[i] - mean) * inv * (1.0f + sc) + sh;
        y[row_base + cidx] = T(result);
    }
"""

_adaln_kernels: dict = {}


def _get_adaln_kernel(C: int, dtype):
    key = (C, dtype)
    k = _adaln_kernels.get(key)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"metalgrad_adaln_fwd_C{C}_{str(dtype).split('.')[-1]}",
            input_names=["x", "scale", "shift", "eps_arr"],
            output_names=["y"],
            source=_ADALN_FWD_SRC,
        )
        _adaln_kernels[key] = k
    return k


def _adaln_fast(x: mx.array, scale: mx.array, shift: mx.array,
                eps: float) -> mx.array:
    """Fused forward — requires C % 32 == 0 and x.shape[-1] == C."""
    orig_shape = x.shape
    B = scale.shape[0]
    C = orig_shape[-1]
    # All non-batch, non-channel axes are spatial; flatten them into R.
    R_total = 1
    for d in orig_shape[1:-1]:
        R_total *= d
    n_rows = B * R_total
    x_flat = x.reshape(n_rows, C)
    eps_arr = mx.array([float(eps)], dtype=x.dtype)
    kernel = _get_adaln_kernel(C, x.dtype)
    (y_flat,) = kernel(
        inputs=[x_flat, scale, shift, eps_arr],
        template=[("C", C), ("R", R_total), ("N_ROWS", n_rows), ("T", x.dtype)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_rows, C)],
        output_dtypes=[x.dtype],
    )
    return y_flat.reshape(orig_shape)


def _adaln_ref(x, scale, shift, eps):
    """Reference built on `mx.fast.layer_norm` (affineless). Used for
    the backward and for shapes the kernel does not take. Its VJP is
    native: forward + backward measured 2.7x faster than with a backward
    through a plain mean/var chain (M3 Pro, (4, 1024, 1152))."""
    extra = x.ndim - 2
    target_shape = (scale.shape[0],) + (1,) * extra + (scale.shape[-1],)
    norm = mx.fast.layer_norm(x, None, None, float(eps))
    return norm * (1.0 + scale.reshape(target_shape)) + shift.reshape(target_shape)


@differentiable(reference=_adaln_ref)
def _adaln_inner(x, scale, shift, eps):
    if x.shape[-1] % 32 == 0 and x.ndim >= 2:
        return _adaln_fast(x, scale, shift, float(eps))
    return _adaln_ref(x, scale, shift, eps)


def adaln(x: mx.array, scale: mx.array, shift: mx.array,
          eps: float = 1e-5) -> mx.array:
    """Adaptive LayerNorm: affineless normalise x, then scale + shift.

    Args:
      x:     (B, ..., C). Last axis is normalised.
      scale: (B, C). Broadcast across non-batch non-channel axes.
      shift: (B, C). Same broadcast.
      eps:   numerical safety on the variance.

    Returns: same shape as x.
    """
    return _adaln_inner(x, scale, shift, eps)


__all__ = ["adaln"]
