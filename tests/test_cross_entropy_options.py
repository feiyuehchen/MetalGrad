"""cross_entropy options: ignore_index, label_smoothing, reduction, N-D
inputs, out-of-range labels, half-precision logits.

Reference: `mlx.nn.losses.cross_entropy` (and plain mx ops for masking).
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from metalgrad.ops import cross_entropy, cross_entropy_per_token
from metalgrad.testing import gradcheck, vjp_check

N, V = 24, 97          # V not a multiple of 32: exercises the striped tail


def _data(seed=0, n=N, v=V, scale=2.0):
    rng = np.random.default_rng(seed)
    logits = mx.array((rng.standard_normal((n, v)) * scale).astype(np.float32))
    labels = mx.array(rng.integers(0, v, n).astype(np.int32))
    return logits, labels


def _ref(logits, labels, *, ignore_index=None, label_smoothing=0.0, reduction="mean"):
    """mx reference with torch semantics for ignore_index."""
    safe = labels if ignore_index is None else mx.where(labels == ignore_index, 0, labels)
    per = nn.losses.cross_entropy(logits, safe, label_smoothing=label_smoothing,
                                  reduction="none")
    if ignore_index is None:
        keep = mx.ones(labels.shape)
    else:
        keep = (labels != ignore_index).astype(mx.float32)
    per = per * keep
    if reduction == "none":
        return per
    if reduction == "sum":
        return mx.sum(per)
    return mx.sum(per) / mx.maximum(mx.sum(keep), 1.0)


def test_label_smoothing_matches_reference():
    logits, labels = _data(1)
    for ls in (0.0, 0.1, 0.3):
        for reduction in ("mean", "sum", "none"):
            vjp_check(
                lambda l: cross_entropy(l, labels, label_smoothing=ls, reduction=reduction),
                lambda l: _ref(l, labels, label_smoothing=ls, reduction=reduction),
                [logits], rtol=2e-5)


def test_smoothing_then_plain_then_smoothing():
    """The forward kernel is specialised on SMOOTH: both variants must
    coexist in one process, in either order."""
    logits, labels = _data(2)
    a1 = float(cross_entropy(logits, labels, label_smoothing=0.2))
    b = float(cross_entropy(logits, labels))
    a2 = float(cross_entropy(logits, labels, label_smoothing=0.2))
    assert a1 == a2
    assert abs(b - float(_ref(logits, labels))) < 1e-5
    assert abs(a1 - float(_ref(logits, labels, label_smoothing=0.2))) < 1e-5
    assert abs(a1 - b) > 1e-3


def test_ignore_index_negative():
    logits, labels = _data(3)
    labels_np = np.array(labels)
    labels_np[::3] = -100
    labels = mx.array(labels_np)
    for reduction in ("mean", "sum", "none"):
        for ls in (0.0, 0.1):
            vjp_check(
                lambda l: cross_entropy(l, labels, ignore_index=-100,
                                        label_smoothing=ls, reduction=reduction),
                lambda l: _ref(l, labels, ignore_index=-100,
                               label_smoothing=ls, reduction=reduction),
                [logits], rtol=2e-5)


def test_ignore_index_is_a_real_token_id():
    """ignore_index=0 (pad id) must drop rows labelled 0 and nothing else."""
    logits, labels = _data(4)
    labels_np = np.array(labels)
    labels_np[:5] = 0
    labels = mx.array(labels_np)
    vjp_check(lambda l: cross_entropy(l, labels, ignore_index=0),
              lambda l: _ref(l, labels, ignore_index=0), [logits], rtol=2e-5)
    per = cross_entropy_per_token(logits, labels, ignore_index=0)
    assert float(mx.abs(per[:5]).max()) == 0.0
    # without ignore_index, label 0 is an ordinary class
    assert float(cross_entropy_per_token(logits, labels)[:5].min()) > 0.0


def test_ignored_rows_get_zero_gradient():
    logits, labels = _data(5)
    labels_np = np.array(labels)
    labels_np[[1, 7, 20]] = -100
    labels = mx.array(labels_np)
    for fn in (lambda l: cross_entropy(l, labels, ignore_index=-100),
               lambda l: mx.sum(cross_entropy_per_token(l, labels, ignore_index=-100))):
        g = mx.grad(fn)(logits)
        assert float(mx.abs(g[[1, 7, 20]]).max()) == 0.0
        assert float(mx.abs(g[0]).max()) > 0.0


def test_all_ignored_mean_is_zero_not_nan():
    logits, _ = _data(6)
    labels = mx.full((N,), -100, dtype=mx.int32)
    loss, g = mx.value_and_grad(lambda l: cross_entropy(l, labels, ignore_index=-100))(logits)
    assert float(loss) == 0.0
    assert float(mx.abs(g).max()) == 0.0


def test_out_of_range_labels_are_memory_safe():
    """A label >= V or < 0 with no ignore_index: loss 0, gradient 0 for
    that row, finite everywhere (the kernel must not read past the row)."""
    logits, labels = _data(7)
    labels_np = np.array(labels)
    labels_np[2] = V            # one past the end
    labels_np[9] = 10 ** 6      # far outside the buffer
    labels_np[11] = -7
    bad = mx.array(labels_np)
    per = cross_entropy_per_token(logits, bad)
    assert [float(per[i]) for i in (2, 9, 11)] == [0.0, 0.0, 0.0]
    good = np.delete(np.arange(N), [2, 9, 11])
    ref = nn.losses.cross_entropy(logits, labels, reduction="none")
    assert float(mx.abs(per[mx.array(good)] - ref[mx.array(good)]).max()) < 1e-5
    for fn in (lambda l: cross_entropy(l, bad),
               lambda l: mx.sum(cross_entropy_per_token(l, bad))):
        g = mx.grad(fn)(logits)
        assert bool(mx.all(mx.isfinite(g)))
        assert float(mx.abs(g[mx.array([2, 9, 11])]).max()) == 0.0


def test_nd_inputs_and_label_dtypes():
    rng = np.random.default_rng(8)
    B, T = 3, 5
    logits = mx.array(rng.standard_normal((B, T, V)).astype(np.float32))
    labels_np = rng.integers(0, V, (B, T))
    labels_np[0, -2:] = -100
    flat = cross_entropy(logits.reshape(B * T, V),
                         mx.array(labels_np.reshape(-1).astype(np.int32)), ignore_index=-100)
    for dt in (np.int32, np.int64):
        labels = mx.array(labels_np.astype(dt))
        assert float(cross_entropy(logits, labels, ignore_index=-100)) == float(flat)
        per = cross_entropy_per_token(logits, labels, ignore_index=-100)
        assert per.shape == (B, T)
        assert float(mx.abs(per[0, -2:]).max()) == 0.0
    vjp_check(lambda l: cross_entropy_per_token(l, labels, ignore_index=-100),
              lambda l: _ref(l, labels, ignore_index=-100, reduction="none"),
              [logits], rtol=2e-5)


def test_argument_validation():
    logits, labels = _data(9)
    for bad in (
        lambda: cross_entropy(logits, labels[:-1]),
        lambda: cross_entropy(logits[0], labels[0]),
        lambda: cross_entropy(logits, labels.astype(mx.float32)),
        lambda: cross_entropy(logits, labels, label_smoothing=1.0),
        lambda: cross_entropy(logits, labels, label_smoothing=-0.1),
        lambda: cross_entropy(logits, labels, reduction="avg"),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_half_precision_logits():
    """FP16 / BF16 logits: float32 loss, gradient in the logits dtype,
    both close to the FP32 result on the same (rounded) logits."""
    logits32, labels = _data(10, n=64, v=512)
    labels_np = np.array(labels)
    labels_np[::4] = -100
    labels = mx.array(labels_np)
    for dt in (mx.float16, mx.bfloat16):
        lg = logits32.astype(dt)
        lg32 = lg.astype(mx.float32)
        for kw in ({}, {"ignore_index": -100, "label_smoothing": 0.1}):
            plain = dict(kw)
            if not kw:
                labels_use = mx.array(np.where(labels_np < 0, 0, labels_np).astype(np.int32))
            else:
                labels_use = labels
            loss, g = mx.value_and_grad(lambda l: cross_entropy(l, labels_use, **plain))(lg)
            loss_r, g_r = mx.value_and_grad(lambda l: _ref(l, labels_use, **plain))(lg32)
            assert loss.dtype == mx.float32 and g.dtype == dt
            assert abs(float(loss) - float(loss_r)) < 1e-4 * max(1.0, abs(float(loss_r)))
            # gradient entries are O(1/N): compare against the FP32 gradient
            # at the resolution of the half type
            tol = 2e-3 if dt == mx.float16 else 1e-2
            err = float(mx.abs(g.astype(mx.float32) - g_r).max()) / float(mx.abs(g_r).max())
            assert err < tol, f"{dt}: grad rel err {err:.2e}"


def test_long_half_precision_sum_does_not_overflow():
    """Per-row losses are float32, so summing many of them is safe even
    when the logits are FP16 (an FP16 sum saturates at 65504)."""
    rng = np.random.default_rng(11)
    n, v = 8192, 64
    logits = mx.array((rng.standard_normal((n, v)) * 6).astype(np.float16))
    labels = mx.array(rng.integers(0, v, n).astype(np.int32))
    total = cross_entropy(logits, labels, reduction="sum")
    ref = mx.sum(nn.losses.cross_entropy(logits.astype(mx.float32), labels, reduction="none"))
    assert bool(mx.isfinite(total))
    assert float(ref) > 65504 * 0.5
    assert abs(float(total) - float(ref)) < 1e-4 * float(ref)


def test_finite_difference_with_options():
    logits, labels = _data(12, n=6, v=40, scale=1.0)
    labels_np = np.array(labels)
    labels_np[1] = -100
    labels = mx.array(labels_np)
    gradcheck(lambda l: cross_entropy(l, labels, ignore_index=-100, label_smoothing=0.1),
              [logits], rtol=2e-2, atol=2e-3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
