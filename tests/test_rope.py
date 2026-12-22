"""RoPE wrappers against an independent NumPy rotation.

`mx.fast.rope(freqs=)` takes reciprocal frequencies; v0.1 passed the
frequencies themselves, which only a finiteness check could not see.
Every variant is compared here with the rotation written out in NumPy
(the Hugging Face convention: pair i with i + dims/2)."""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from metalgrad.ops import (
    rope_linear_pi,
    rope_llama3,
    rope_ntk_aware,
    rope_standard,
    rope_yarn,
)

D, T = 64, 40


def _x(seed=0, dtype=mx.float32):
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((2, 3, T, D)).astype(np.float32)).astype(dtype)


def _rotate(x, theta, offset=0):
    """x * cos + rotate_half(x) * sin with angle[p, i] = (p + offset) * theta[i]."""
    x = np.array(x.astype(mx.float32), dtype=np.float64)
    ang = (np.arange(x.shape[-2]) + offset)[:, None] * np.asarray(theta)[None]
    emb = np.concatenate([ang, ang], axis=-1)
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * np.cos(emb) + rot * np.sin(emb)


def _theta(base=10000.0, dims=D):
    return base ** (-np.arange(0, dims, 2, dtype=np.float64) / dims)


def _err(y, ref):
    return float(np.abs(np.array(y.astype(mx.float32), dtype=np.float64) - ref).max())


@pytest.mark.parametrize("base", [10000.0, 500000.0, 1000000.0])
@pytest.mark.parametrize("offset", [0, 7])
def test_standard_matches_numpy_and_builtin(base, offset):
    x = _x()
    y = rope_standard(x, D, base=base, offset=offset)
    assert _err(y, _rotate(x, _theta(base), offset)) < 1e-4
    builtin = mx.fast.rope(x, D, traditional=False, base=base, scale=1.0, offset=offset)
    assert float(mx.abs(y - builtin).max()) < 1e-5
    if offset == 0:
        assert float(mx.abs(y - nn.RoPE(D, base=base)(x)).max()) < 1e-5


def test_linear_pi_and_ntk():
    x = _x(1)
    assert _err(rope_linear_pi(x, D, scale=4.0), _rotate(x, _theta() / 4.0)) < 1e-4
    new_base = 10000.0 * 4.0 ** (D / (D - 2.0))
    assert _err(rope_ntk_aware(x, D, scale=4.0), _rotate(x, _theta(new_base))) < 1e-4


def test_llama3_matches_reference_formula():
    # the piecewise rule of transformers' _compute_llama3_parameters
    base, factor, lo, hi, old_len = 500000.0, 32.0, 1.0, 4.0, 8192
    inv = _theta(base)
    wavelen = 2 * math.pi / inv
    out = np.where(wavelen > old_len / lo, inv / factor, inv)
    smooth = (old_len / wavelen - lo) / (hi - lo)
    medium = ~(wavelen < old_len / hi) & ~(wavelen > old_len / lo)
    out = np.where(medium, (1 - smooth) * out / factor + smooth * out, out)
    assert medium.any() and (wavelen > old_len / lo).any()   # all three bands hit
    x = _x(2)
    y = rope_llama3(x, D, factor=factor, low_freq_factor=lo, high_freq_factor=hi,
                    original_max_pos=old_len, base=base)
    assert _err(y, _rotate(x, out)) < 1e-4


def test_yarn_matches_paper_formula():
    base, scale, old_len, fast, slow = 10000.0, 4.0, 256, 32.0, 1.0
    inv = _theta(base)
    rotations = old_len * inv / (2 * math.pi)
    ramp = np.clip((rotations - slow) / (fast - slow), 0.0, 1.0)
    out = (1 - ramp) * inv / scale + ramp * inv
    assert 0 < ramp.min() + 1 and ((ramp > 0) & (ramp < 1)).any()
    x = _x(3)
    y = rope_yarn(x, D, original_max_pos=old_len, scale=scale,
                  beta_fast=fast, beta_slow=slow, base=base)
    assert _err(y, _rotate(x, out)) < 1e-4


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_half_precision_keeps_dtype_and_stays_close(dtype):
    x = _x(4, dtype)
    y = rope_standard(x, D, base=1000000.0, offset=3)
    assert y.dtype == dtype
    # output rounding only: the frequency table and angles are float32
    assert _err(y, _rotate(x, _theta(1000000.0), 3)) < 0.05


def test_relative_position_property():
    # <rope(q)[m], rope(k)[n]> depends on m - n only
    q, k = _x(5), _x(6)
    a = np.array(rope_standard(q, D, offset=0)); b = np.array(rope_standard(k, D, offset=0))
    a2 = np.array(rope_standard(q, D, offset=11)); b2 = np.array(rope_standard(k, D, offset=11))
    assert np.allclose((a * b).sum(-1), (a2 * b2).sum(-1), atol=1e-3)
    dots = (a[..., 5, :] * b[..., 2, :]).sum(-1)
    # same content vectors placed 3 apart elsewhere give the same product
    q0 = mx.array(np.broadcast_to(np.array(q)[..., 5:6, :], q.shape))
    k0 = mx.array(np.broadcast_to(np.array(k)[..., 2:3, :], k.shape))
    aa = np.array(rope_standard(q0, D)); bb = np.array(rope_standard(k0, D))
    assert np.allclose((aa[..., 20, :] * bb[..., 17, :]).sum(-1), dots, atol=1e-3)
