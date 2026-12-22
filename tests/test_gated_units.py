"""SwiGLU / GeGLU: the backward kernels against MLX autograd of the formula."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from metalgrad.ops import geglu, swiglu


def _silu(a):
    return a * mx.sigmoid(a)


def _gelu(a):
    return 0.5 * a * (1 + mx.tanh(0.7978845608 * (a + 0.044715 * a * a * a)))


CASES = [(swiglu, _silu), (geglu, _gelu)]


@pytest.mark.parametrize("op,f", CASES)
@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-5), (mx.float16, 4e-3), (mx.bfloat16, 3e-2)])
@pytest.mark.parametrize("shape_b", [(3, 5, 70), (70,)])
def test_gradients(op, f, dtype, tol, shape_b):
    rng = np.random.default_rng(0)
    a, b, w = (mx.array(rng.standard_normal(s).astype(np.float32) * 2)
               for s in ((3, 5, 70), shape_b, (3, 5, 70)))
    want = mx.grad(lambda a, b: (f(a) * b * w).sum(), argnums=(0, 1))(a, b)
    a, b, w = (x.astype(dtype) for x in (a, b, w))
    got = mx.grad(lambda a, b: (op(a, b) * w).astype(mx.float32).sum(), argnums=(0, 1))(a, b)
    for g, r in zip(got, want):
        assert g.dtype == dtype and g.shape == r.shape
        g, r = np.array(g.astype(mx.float32)), np.array(r)
        assert np.abs(g - r).max() <= tol * np.abs(r).max()


@pytest.mark.parametrize("op", [swiglu, geglu])
def test_large_inputs_stay_finite(op):
    a = mx.array([-1e4, -100.0, -20.0, 0.0, 20.0, 100.0, 1e4])
    ga, gb = mx.grad(lambda a, b: op(a, b).sum(), argnums=(0, 1))(a, mx.ones_like(a))
    assert np.allclose(np.array(ga), [0, 0, 0, 0.5, 1, 1, 1], atol=1e-5)
    assert np.allclose(np.array(gb), [0, 0, 0, 0, 20, 100, 1e4], atol=1e-3)
