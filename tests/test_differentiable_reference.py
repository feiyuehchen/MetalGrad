"""`differentiable(reference=...)`, `vjp_check`, and the norm op paths."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from metalgrad import differentiable
from metalgrad.ops import adaln, group_norm, layer_norm, rms_norm
from metalgrad.testing import vjp_check


def _arr(*shape, seed=0, scale=0.5, dtype=mx.float32):
    rng = np.random.default_rng(seed)
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(dtype)


# A forward that mx.grad cannot trace: a raw Metal kernel.
_SCALE_ADD = mx.fast.metal_kernel(
    name="test_scale_add",
    input_names=["x", "w"],
    output_names=["y"],
    source="""
        uint i = thread_position_in_grid.x;
        y[i] = x[i] * w[i % w_shape[0]] + 1.0f;
    """,
)


def _kernel_fwd(x, w):
    (y,) = _SCALE_ADD(inputs=[x, w], grid=(x.size, 1, 1), threadgroup=(32, 1, 1),
                      output_shapes=[x.shape], output_dtypes=[x.dtype])
    return y


def _mx_fwd(x, w):
    return x * w + 1.0


def test_raw_kernel_has_no_vjp():
    """The premise of the library: without a VJP, mx.grad raises."""
    x, w = _arr(4, 8), _arr(8, seed=1)
    try:
        mx.eval(mx.grad(lambda x: mx.sum(_kernel_fwd(x, w)))(x))
    except Exception as e:      # ValueError from the CustomKernel primitive
        assert "vjp" in str(e).lower() or "not implemented" in str(e).lower(), e
        return
    raise AssertionError("expected mx.grad through a raw metal_kernel to fail")


def test_reference_form_gives_gradients():
    op = differentiable(_kernel_fwd, reference=_mx_fwd)
    x, w = _arr(4, 8), _arr(8, seed=1)
    errs = vjp_check(op, _mx_fwd, [x, w])
    assert set(errs) == {"out0", "grad0", "grad1"}


def test_reference_form_as_decorator_with_scalar_and_int_args():
    calls = {"fwd": 0}

    def ref(x, idx, power, w):
        return mx.take(x, idx, axis=-1) ** power * w

    @differentiable(reference=ref)
    def op(x, idx, power, w):
        calls["fwd"] += 1
        return mx.take(x, idx, axis=-1) ** power * w

    x = mx.abs(_arr(3, 10)) + 0.5
    idx = mx.array([0, 3, 3, 7], dtype=mx.int32)
    w = _arr(4, seed=2)
    vjp_check(op, ref, [x, idx, 3, w])
    assert calls["fwd"] > 0
    # integer array and Python scalar receive no gradient; floats do
    gx, gw = mx.grad(lambda x, w: mx.sum(op(x, idx, 3, w)), argnums=(0, 1))(x, w)
    assert gx.shape == x.shape and gw.shape == w.shape


def test_reference_form_single_argument_and_multiple_outputs():
    def ref(x):
        return mx.sin(x), x * x

    op = differentiable(lambda x: (mx.sin(x), x * x), reference=ref)
    vjp_check(op, ref, [_arr(5, 7)])


def test_argnums_restricts_gradients():
    def ref(x, w):
        return x * w

    op = differentiable(lambda x, w: x * w, reference=ref, argnums=(0,))
    x, w = _arr(6), _arr(6, seed=3)
    gx = mx.grad(lambda x: mx.sum(op(x, w)))(x)
    assert float(mx.abs(gx - w).max()) < 1e-6


def test_explicit_vjp_overrides_reference():
    op = differentiable(lambda x: x * 2.0, reference=lambda x: x * 2.0)

    @op.vjp
    def _(primals, cotangent, output):
        return cotangent * 5.0          # deliberately not the true VJP

    g = mx.grad(lambda x: mx.sum(op(x)))(_arr(4))
    assert float(mx.abs(g - 5.0).max()) == 0.0


def test_vjp_check_catches_a_wrong_backward():
    op = differentiable(lambda x: mx.sin(x))

    @op.vjp
    def _(primals, cotangent, output):
        return cotangent * mx.cos(primals) * 1.001      # 0.1 % off

    try:
        vjp_check(op, mx.sin, [_arr(8, 8)])
    except AssertionError as e:
        assert "grad of arg 0" in str(e)
    else:
        raise AssertionError("vjp_check accepted a wrong VJP")
    # and a wrong forward
    try:
        vjp_check(lambda x: mx.sin(x) + 1e-3, mx.sin, [_arr(8, 8)])
    except AssertionError as e:
        assert "output 0" in str(e)
    else:
        raise AssertionError("vjp_check accepted a wrong forward")


# ── norm ops: every implementation path against one mx reference ──────────

def _rms_ref(x, w, eps=1e-6):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _ln_ref(x, w, b, eps=1e-5):
    m = mx.mean(x, axis=-1, keepdims=True)
    v = mx.mean((x - m) ** 2, axis=-1, keepdims=True)
    return (x - m) * mx.rsqrt(v + eps) * w + b


def _gn_ref(x, w, b, G, eps=1e-5):
    s = x.shape
    xr = x.reshape(s[:-1] + (G, s[-1] // G))
    m = mx.mean(xr, axis=-1, keepdims=True)
    v = mx.mean((xr - m) ** 2, axis=-1, keepdims=True)
    return ((xr - m) * mx.rsqrt(v + eps)).reshape(s) * w + b


def _adaln_ref(x, sc, sh, eps=1e-5):
    shape = (sc.shape[0],) + (1,) * (x.ndim - 2) + (sc.shape[-1],)
    m = mx.mean(x, axis=-1, keepdims=True)
    v = mx.mean((x - m) ** 2, axis=-1, keepdims=True)
    return (x - m) * mx.rsqrt(v + eps) * (1 + sc.reshape(shape)) + sh.reshape(shape)


def test_rms_norm_both_impls():
    for C in (64, 96, 40):                 # 40: metal impl falls back to mx ops
        x, w = _arr(3, 5, C), 1 + _arr(C, seed=1, scale=0.1)
        for impl in ("fast", "metal"):
            vjp_check(lambda x, w: rms_norm(x, w, 1e-6, impl=impl), _rms_ref, [x, w], rtol=5e-5)


def test_layer_norm_both_impls():
    for C in (64, 96, 40):
        x, w, b = _arr(3, 5, C), 1 + _arr(C, seed=1, scale=0.1), _arr(C, seed=2, scale=0.1)
        for impl in ("fast", "metal"):
            vjp_check(lambda x, w, b: layer_norm(x, w, b, 1e-5, impl=impl), _ln_ref,
                      [x, w, b], rtol=5e-5)
    # the fast path takes an affineless call
    y = layer_norm(x, None, None)
    assert float(mx.abs(y - _ln_ref(x, 1.0, 0.0)).max()) < 1e-5


def test_norm_impl_argument_is_validated():
    x, w = _arr(2, 64), _arr(64)
    for bad in (lambda: rms_norm(x, w, impl="cuda"),
                lambda: layer_norm(x, w, w, impl="cuda"),
                lambda: layer_norm(x, None, None, impl="metal")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_group_norm_kernel_and_fallback_shapes():
    # (C, G): 128/4 = 32 per group → Metal kernel; 120/4 = 30 and 48/3 = 16 → fallback
    for C, G in ((128, 4), (256, 2), (120, 4), (48, 3)):
        for lead in ((2, 6), (2, 3, 4)):
            x = _arr(*lead, C)
            w, b = 1 + _arr(C, seed=1, scale=0.1), _arr(C, seed=2, scale=0.1)
            vjp_check(lambda x, w, b: group_norm(x, w, b, G),
                      lambda x, w, b: _gn_ref(x, w, b, G), [x, w, b], rtol=5e-5)


def test_adaln_kernel_and_fallback_shapes():
    for C in (64, 96, 40):
        for lead in ((2, 6), (2, 3, 4)):
            x = _arr(*lead, C)
            sc, sh = _arr(lead[0], C, seed=1, scale=0.2), _arr(lead[0], C, seed=2, scale=0.2)
            vjp_check(adaln, _adaln_ref, [x, sc, sh], rtol=5e-5)


def test_norms_in_half_precision():
    """FP16 / BF16 in → same dtype out, values and gradients close to the
    FP32 reference on the same inputs."""
    C = 64
    for dt, tol in ((mx.float16, 5e-3), (mx.bfloat16, 4e-2)):
        x = _arr(2, 8, C, dtype=dt)
        w = (1 + _arr(C, seed=1, scale=0.1)).astype(dt)
        b = _arr(C, seed=2, scale=0.1, dtype=dt)
        sc, sh = _arr(2, C, seed=3, scale=0.2, dtype=dt), _arr(2, C, seed=4, scale=0.2, dtype=dt)
        f32 = lambda a: a.astype(mx.float32)
        cases = [
            ("rms fast", lambda x: rms_norm(x, w), lambda x: _rms_ref(x, f32(w))),
            ("rms metal", lambda x: rms_norm(x, w, impl="metal"), lambda x: _rms_ref(x, f32(w))),
            ("ln fast", lambda x: layer_norm(x, w, b), lambda x: _ln_ref(x, f32(w), f32(b))),
            ("ln metal", lambda x: layer_norm(x, w, b, impl="metal"),
             lambda x: _ln_ref(x, f32(w), f32(b))),
            ("gn", lambda x: group_norm(x, w, b, 2), lambda x: _gn_ref(x, f32(w), f32(b), 2)),
            ("adaln", lambda x: adaln(x, sc, sh), lambda x: _adaln_ref(x, f32(sc), f32(sh))),
        ]
        for name, op, ref in cases:
            y = op(x)
            assert y.dtype == dt, f"{name} {dt}: output dtype {y.dtype}"
            y_ref = ref(f32(x))
            err = float(mx.abs(f32(y) - y_ref).max()) / float(mx.abs(y_ref).max())
            assert err < tol, f"{name} {dt}: value rel err {err:.2e}"
            g = mx.grad(lambda x: mx.sum(f32(op(x)) ** 2))(x)
            g_ref = mx.grad(lambda x: mx.sum(ref(x) ** 2))(f32(x))
            assert g.dtype == dt
            gerr = float(mx.abs(f32(g) - g_ref).max()) / float(mx.abs(g_ref).max())
            assert gerr < 10 * tol, f"{name} {dt}: grad rel err {gerr:.2e}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
