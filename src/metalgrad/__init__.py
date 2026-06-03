"""metalgrad — differentiable Metal kernels for Apple Silicon training.

Public API:

  differentiable(forward_fn)
      Decorator that registers a Metal-kernel forward and a Python
      backward (using `mx.custom_function` under the hood).

  ops.*
      30+ pre-built ops: fast Metal forward + correct VJP. Norms,
      activations, losses, RoPE variants, training utilities, and
      thin re-exports for already-optimal mx ops (matmul, attention).
      See ``from metalgrad.ops import ...`` for the full list.

  testing.gradcheck(fn, inputs, rtol=1e-3)
      Finite-difference gradient checker. CI uses this to guarantee
      backward correctness for every shipped op.
"""

__version__ = "0.1.0"

from metalgrad.differentiable import differentiable

__all__ = ["differentiable"]
