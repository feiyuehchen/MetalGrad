"""metalgrad — differentiable Metal kernels for Apple Silicon training.

Public API:

  differentiable(forward_fn, reference=None)
      Decorator that registers a Metal-kernel forward and a Python
      backward (using `mx.custom_function` under the hood). With
      `reference=`, the backward is derived from an mx-ops
      implementation of the same function.

  ops.*
      30+ pre-built ops: fast Metal forward + correct VJP. Norms,
      activations, losses, RoPE variants, training utilities, and
      thin re-exports for already-optimal mx ops (matmul, attention).
      See ``from metalgrad.ops import ...`` for the full list.

  testing.gradcheck(fn, inputs, rtol=1e-3)
      Finite-difference gradient checker.

  testing.vjp_check(op, reference, inputs)
      Outputs and gradients of an op against a reference written in mx
      ops, exact to rounding.

  finetune.*
      QLoRA + SFT / DPO / PPO trainers for small causal LMs.
"""

__version__ = "0.2.0"

from metalgrad.differentiable import differentiable

__all__ = ["differentiable"]
