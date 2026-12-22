"""Gradient checkers.

`gradcheck` validates that `mx.grad(fn)` matches numerical gradients
within tolerance; `vjp_check` compares an op with a reference written
in mx ops (outputs and gradients, exact to rounding). Every op we ship
must pass both.

Usage:

    from metalgrad.testing import gradcheck

    def fn(x, w):
        return mx.sum(my_op(x, w) ** 2)

    gradcheck(fn, [x, w], rtol=1e-3)         # raises AssertionError if off
"""
from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import numpy as np


def _to_np(a) -> np.ndarray:
    return np.array(a, copy=False)


def _set_idx(arr: mx.array, idx: tuple, value: float) -> mx.array:
    """Out-of-place: return a copy of `arr` with arr[idx] = value."""
    np_arr = _to_np(arr).copy()
    np_arr[idx] = value
    return mx.array(np_arr, dtype=arr.dtype)


def _iter_indices(shape: tuple, sample: int | None):
    """Yield index tuples into a tensor of `shape`. If `sample` is set,
    yield at most `sample` random indices (so gradcheck stays cheap on
    big tensors)."""
    flat_n = int(np.prod(shape))
    if sample is None or sample >= flat_n:
        for flat in range(flat_n):
            yield np.unravel_index(flat, shape)
    else:
        rng = np.random.default_rng(0)
        chosen = rng.choice(flat_n, size=sample, replace=False)
        for flat in chosen:
            yield np.unravel_index(int(flat), shape)


def gradcheck(fn,
              inputs: Sequence[mx.array],
              *,
              argnums: Sequence[int] | None = None,
              eps: float = 1e-3,
              rtol: float = 1e-2,
              atol: float = 1e-3,
              sample: int | None = 64,
              verbose: bool = False) -> None:
    """Verify autograd matches finite differences.

    Args:
      fn:       callable mapping `(*inputs) -> scalar mx.array`.
      inputs:   sequence of mx.arrays. Should be float dtype.
      argnums:  which inputs to differentiate w.r.t. Default = all floats.
      eps:      finite-difference step.
      rtol/atol: tolerances. Element passes if
                  |fd - ad| < atol + rtol * |fd|
      sample:   max number of elements to spot-check per input. None = all.
      verbose:  print per-element diagnostics.

    Raises AssertionError on the first failed element with a clear diff.
    """
    inputs = list(inputs)
    if argnums is None:
        argnums = list(range(len(inputs)))
    argnums = tuple(argnums)

    # Force-eval forward once so we hit any kernel-compile errors here,
    # not inside the finite-difference loop.
    fn(*inputs)

    grads = mx.grad(fn, argnums=argnums)(*inputs)
    if not isinstance(grads, tuple):
        grads = (grads,)
    mx.eval(*grads)

    for ai, arg_i in enumerate(argnums):
        ad_grad = grads[ai]
        x = inputs[arg_i]
        ad_np = _to_np(ad_grad)
        if ad_np.shape != x.shape:
            raise AssertionError(
                f"arg {arg_i}: grad shape {ad_np.shape} != input shape {x.shape}"
            )

        for idx in _iter_indices(tuple(x.shape), sample):
            orig = float(_to_np(x)[idx])
            x_plus = list(inputs)
            x_minus = list(inputs)
            x_plus[arg_i] = _set_idx(x, idx, orig + eps)
            x_minus[arg_i] = _set_idx(x, idx, orig - eps)
            f_plus = float(_to_np(fn(*x_plus)))
            f_minus = float(_to_np(fn(*x_minus)))
            fd = (f_plus - f_minus) / (2 * eps)
            ad = float(ad_np[idx])
            tol = atol + rtol * abs(fd)
            if verbose:
                print(f"  arg{arg_i}{list(idx)}: fd={fd:+.5f}  ad={ad:+.5f}  diff={abs(fd-ad):.2e}  tol={tol:.2e}")
            if abs(fd - ad) > tol:
                raise AssertionError(
                    f"gradcheck FAIL at arg {arg_i}, index {idx}: "
                    f"finite_diff={fd:.6f}, autograd={ad:.6f}, "
                    f"|diff|={abs(fd-ad):.2e} > tol={tol:.2e}"
                )

    # Reached here = every sampled element passes.


def _rel_err(a: mx.array, b: mx.array) -> float:
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float(mx.abs(a - b).max()) / max(float(mx.abs(b).max()), 1e-9)


def vjp_check(op,
              reference,
              inputs: Sequence,
              *,
              argnums: Sequence[int] | None = None,
              rtol: float = 1e-5,
              seed: int = 0) -> dict[str, float]:
    """Check an op against a reference written in mx ops.

    Compares the outputs, then the gradients of `sum(output * c)` for a
    random cotangent `c`, so every output element takes part (a plain
    `sum` or `sum(y**2)` hides sign and scale errors that cancel).
    This is the check finite differences cannot give: it is exact to
    FP32 rounding, and it works in FP16 / BF16 where a finite
    difference is pure noise.

    Args:
      op, reference: callables taking `*inputs`; one array or a
                tuple / list of arrays out.
      inputs:   positional arguments (arrays and Python scalars).
      argnums:  inputs to differentiate. Default = floating-point arrays.
      rtol:     bound on `max|a - b| / max|b|`, per output and gradient.
      seed:     seed of the random cotangent.

    Returns the measured relative errors, keyed `out{i}` / `grad{i}`.
    Raises AssertionError naming the first quantity over `rtol`.
    """
    inputs = list(inputs)
    if argnums is None:
        argnums = [i for i, a in enumerate(inputs)
                   if isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.floating)]
    argnums = tuple(argnums)

    def as_list(out):
        return list(out) if isinstance(out, (tuple, list)) else [out]

    out_o, out_r = as_list(op(*inputs)), as_list(reference(*inputs))
    if len(out_o) != len(out_r):
        raise AssertionError(f"op returns {len(out_o)} outputs, reference {len(out_r)}")
    errs: dict[str, float] = {}
    rng = np.random.default_rng(seed)
    cots = []
    for i, (o, r) in enumerate(zip(out_o, out_r)):
        if o.shape != r.shape:
            raise AssertionError(f"output {i}: shape {o.shape} != reference {r.shape}")
        errs[f"out{i}"] = _rel_err(o, r)
        if errs[f"out{i}"] > rtol:
            raise AssertionError(
                f"vjp_check FAIL: output {i} rel err {errs[f'out{i}']:.2e} > rtol={rtol:.0e}")
        cots.append(mx.array(rng.standard_normal(o.shape).astype(np.float32)))

    def loss_of(fn):
        def loss(*args):
            return sum(mx.sum(o.astype(mx.float32) * c)
                       for o, c in zip(as_list(fn(*args)), cots))
        return loss

    g_o = mx.grad(loss_of(op), argnums=argnums)(*inputs)
    g_r = mx.grad(loss_of(reference), argnums=argnums)(*inputs)
    if len(argnums) == 1:
        g_o, g_r = (g_o,), (g_r,)
    for arg_i, a, b in zip(argnums, g_o, g_r):
        if a.shape != b.shape:
            raise AssertionError(f"grad {arg_i}: shape {a.shape} != reference {b.shape}")
        errs[f"grad{arg_i}"] = _rel_err(a, b)
        if errs[f"grad{arg_i}"] > rtol:
            raise AssertionError(
                f"vjp_check FAIL: grad of arg {arg_i} rel err "
                f"{errs[f'grad{arg_i}']:.2e} > rtol={rtol:.0e}")
    return errs


__all__ = ["gradcheck", "vjp_check"]
