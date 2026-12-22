"""Core wrapper: turn a forward Metal kernel into an autograd-safe op.

The wrapper is a thin layer over `mx.custom_function`. We re-export it
under our own name (`metalgrad.differentiable`) to:

  1. Provide a stable API surface that does not move when MLX renames
     things upstream.
  2. Make the intent explicit at the call site — `@differentiable` reads
     better than `@mx.custom_function` when the whole point of the
     library is autograd safety.

API:

    @differentiable
    def my_op(x, w, b):
        return _my_metal_kernel(x, w, b)

    @my_op.vjp
    def _(primals, cotangent, output):
        x, w, b = primals
        gy, = (cotangent,) if not isinstance(cotangent, tuple) else cotangent
        gx = ...   # use mx ops; this is allowed to be slower than forward
        gw = ...
        gb = ...
        return gx, gw, gb

Returning gradients from a hand-written `.vjp`: MLX drops `None`
entries and matches the rest to the *array* arguments in order. `None`
is safe for a Python scalar and for trailing array arguments (integer
labels passed last); for an array argument followed by one that does
get a gradient, return `mx.zeros_like(arg)` or the later gradients land
on the wrong argument without an error.

If you do not define `.vjp`, `mx.grad` will fall back to tracing through
the forward — which, for an `mx.fast.metal_kernel` call, raises
`Primitive::vjp Not implemented for CustomKernel`. So always pair a
metal-kernel forward with an explicit `.vjp`, or pass `reference=`:

    @differentiable(reference=my_op_mx)     # backward = mx.vjp of my_op_mx
    def my_op(x, w, b):
        return _my_metal_kernel(x, w, b)
"""
from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx


def _reference_vjp(reference, argnums):
    """Build a `.vjp` that differentiates `reference` (written in mx ops)
    in place of the custom forward."""

    def _vjp(primals, cotangent, output):
        single = isinstance(primals, mx.array)
        args = [primals] if single else list(primals)
        if argnums is None:
            idx = [i for i, a in enumerate(args)
                   if isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.floating)]
        else:
            idx = list(argnums)

        def ref(*diff):
            full = list(args)
            for i, d in zip(idx, diff):
                full[i] = d
            out = reference(*full)
            return list(out) if isinstance(out, (tuple, list)) else out

        cots = list(cotangent) if isinstance(cotangent, (tuple, list)) else [cotangent]
        _, grads = mx.vjp(ref, [args[i] for i in idx], cots)
        # MLX drops `None` entries and matches what is left to the array
        # arguments in order, so an array argument without a gradient
        # must still hold its place: zeros, not None.
        full_grads = [mx.zeros_like(a) if isinstance(a, mx.array) else None for a in args]
        for i, g in zip(idx, grads):
            full_grads[i] = g
        return full_grads[0] if single else tuple(full_grads)

    return _vjp


def differentiable(fn=None, *, reference=None, argnums: Sequence[int] | None = None):
    """Make `fn` an autograd-safe op.

    Plain form, equivalent to `mx.custom_function(fn)`; pair it with an
    explicit `.vjp`:

        @differentiable
        def my_op(x, w): ...

        @my_op.vjp
        def _(primals, cotangent, output): ...

    Reference form: give an implementation of the same function written
    in mx ops, and the backward is derived from it with `mx.vjp`:

        @differentiable(reference=my_op_mx)
        def my_op(x, w):
            return _my_metal_kernel(x, w)

    `reference` takes the same positional arguments as `fn` and returns
    the same output(s). Only the gradient graph of `reference` is
    evaluated in the backward, not its output, so a fast forward keeps
    its speed outside `mx.grad` and costs one reference backward inside
    it. `argnums` selects the arguments that receive a gradient; the
    default is every floating-point `mx.array` argument (integer arrays
    get zeros, Python scalars nothing). A later `@op.vjp` replaces the
    derived backward.

    The returned object exposes `.vjp`, `.jvp`, and `.vmap` decorators
    matching MLX's `custom_function` interface.
    """
    if fn is None:
        return lambda f: differentiable(f, reference=reference, argnums=argnums)
    op = mx.custom_function(fn)
    if reference is not None:
        op.vjp(_reference_vjp(reference, argnums))
    return op


__all__ = ["differentiable"]
