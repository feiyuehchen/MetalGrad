"""Gated delta rule: the kernel and its adjoint against the
token-by-token definition differentiated by MLX autograd."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from metalgrad.ops import gated_delta


def _inputs(b=2, t=37, hk=2, hv=4, kd=8, vd=40, seed=0):
    rng = np.random.default_rng(seed)

    def f(*s):
        return rng.standard_normal(s).astype(np.float32)

    q, k = f(b, t, hk, kd), f(b, t, hk, kd)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) * np.sqrt(kd)
    decay = np.exp(-np.abs(f(b, t, hv)))
    beta = 1 / (1 + np.exp(-f(b, t, hv)))
    return [mx.array(a) for a in (q, k, f(b, t, hv, vd), decay, beta, f(b, hv, kd, vd))]


SHAPES = [dict(), dict(b=1, t=1), dict(t=16, vd=32), dict(t=17, hk=4), dict(kd=6, vd=5),
          dict(t=50, hk=1, hv=3, kd=16, vd=64)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("with_state", [True, False])
def test_forward_matches_definition(shape, with_state):
    *args, state = _inputs(**shape)
    state = state if with_state else None
    a, sa = gated_delta(*args, state)
    b, sb = gated_delta(*args, state, impl="mx")
    assert a.shape == args[2].shape
    assert np.allclose(np.array(a), np.array(b), atol=2e-5)
    assert np.allclose(np.array(sa), np.array(sb), atol=2e-5)


@pytest.mark.parametrize("shape", SHAPES)
def test_backward_matches_autograd_of_the_definition(shape):
    args = _inputs(**shape)
    rng = np.random.default_rng(9)
    wo = mx.array(rng.standard_normal(args[2].shape).astype(np.float32))
    ws = mx.array(rng.standard_normal(args[5].shape).astype(np.float32))

    def loss(impl):
        def f(*a):
            o, s = gated_delta(*a, impl=impl)
            return (o * wo).sum() + (s * ws).sum()
        return f

    names = ["q", "k", "v", "decay", "beta", "state"]
    got = mx.grad(loss("metal"), argnums=tuple(range(6)))(*args)
    want = mx.grad(loss("mx"), argnums=tuple(range(6)))(*args)
    for n, g, w in zip(names, got, want):
        g, w = np.array(g), np.array(w)
        assert np.abs(g - w).max() <= 2e-5 * max(1.0, np.abs(w).max()), n


def test_two_steps_equal_one_pass_and_dtype():
    q, k, v, d, be, s = _inputs(t=30)
    whole, last = gated_delta(q, k, v, d, be, s)
    a, mid = gated_delta(q[:, :11], k[:, :11], v[:, :11], d[:, :11], be[:, :11], s)
    b, end = gated_delta(q[:, 11:], k[:, 11:], v[:, 11:], d[:, 11:], be[:, 11:], mid)
    assert np.allclose(np.array(mx.concatenate([a, b], axis=1)), np.array(whole), atol=1e-6)
    assert np.allclose(np.array(end), np.array(last), atol=1e-6)
    h, hs = gated_delta(q, k, v.astype(mx.float16), d, be, s)
    assert h.dtype == mx.float16 and hs.dtype == mx.float32


def test_bad_arguments():
    q, k, v, d, be, s = _inputs(hk=2, hv=4)
    with pytest.raises(ValueError):
        gated_delta(q, k, v[:, :, :3], d[..., :3], be[..., :3])
    with pytest.raises(ValueError):
        gated_delta(q, k, v, d, be, impl="cpu")
