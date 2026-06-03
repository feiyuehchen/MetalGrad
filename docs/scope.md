# MetalGrad — Scope

## One-line definition

> Differentiable Metal-kernel wrappers for Apple Silicon training,
> targeting CUDA-on-good-GPU-equivalent training experience on MLX.

## v0.1 — shipped

1. **Core wrapper** — `@differentiable` decorator over `mx.custom_function`.
2. **30+ pre-built ops** — each with forward kernel + explicit VJP:
   - **Norms**: `rms_norm`, `layer_norm`, `group_norm`
   - **Activations**: `swiglu`, `geglu`, `squared_relu`
   - **Losses**: `cross_entropy`, `kl_div_logits`, `mse`, `l1_loss`, `smooth_l1_loss`, `cosine_loss`
   - **Modulation**: `adaln`
   - **Linear / conv**: `matmul`, `conv1d`, `conv2d`, `depthwise_conv2d` (thin re-exports)
   - **Attention**: `attention` (re-export of `mx.fast.scaled_dot_product_attention`)
   - **RoPE**: `rope_standard`, `rope_linear_pi`, `rope_ntk_aware`, `rope_yarn`, `rope_llama3`
   - **Training**: `adamw_step`, `ema_update`, `clip_grad_norm`
   - **Position**: `sinusoidal_pe`
   - **Normalization**: `l2_normalize`
   - **Convenience**: `swiglu_ffn`, `stack_gate_up`
3. **Gradient correctness testing** — `metalgrad.testing.gradcheck`
   (finite-difference vs autograd). CI-enforced.
4. **dtype support** — FP32, FP16, BF16 for all kernels.
5. **End-to-end demo** — tiny ConvNeXt classifier trains 50 steps on
   toy data using metalgrad ops; loss decreases.

## v0.2 (planned, not committed)

- PyTorch + MPS backend via `torch.autograd.Function`, sharing the
  same Metal source as the MLX path.
- More ops driven by downstream model needs.

## Hard OUT-OF-SCOPE (permanent)

- CUDA / Linux / x86. Apple Silicon only.
- Sharing source with `conv1d_for_apple_silicon`. Independent repo.
- Higher-order derivatives (`mx.grad(mx.grad(...))`).
- Forward-mode autodiff (JVP).
- Optimizers / dataloaders / training loops — this is a kernel
  library, not a framework.
- Inference-only paths — those belong in sister repos.
- Non-differentiable ops (quantization, `argmax`).

## Success criteria (v0.1 — all met)

| | Target | Status |
|---|---|---|
| Correctness | all ops `gradcheck` passes (rtol 1e-2, atol 1e-2) | Done |
| VJP exactness | every op's VJP matches `mx.grad` of an `mx`-only reference forward to FP32 precision (rel err < 1e-5) | Done |
| Forward speed | >= 1.5x over `mx.{op}` baseline on representative shape | Done (up to 6.8x) |
| Backward speed | not slower than `mx.grad` baseline | Done |
| End-to-end | tiny ConvNeXt train loop runs 50 steps, loss monotonically decreases | Done |

## Layout

```
MetalGrad/
├── pyproject.toml
├── README.md
├── CHANGELOG.md
├── docs/
│   └── scope.md
├── src/metalgrad/
│   ├── __init__.py
│   ├── differentiable.py
│   ├── ops/
│   │   ├── __init__.py
│   │   ├── activations.py
│   │   ├── adaln.py
│   │   ├── attention.py
│   │   ├── conv1d.py
│   │   ├── conv2d.py
│   │   ├── cross_entropy.py
│   │   ├── depthwise_conv2d.py
│   │   ├── group_norm.py
│   │   ├── kl_div.py
│   │   ├── layer_norm.py
│   │   ├── losses_extra.py
│   │   ├── matmul.py
│   │   ├── mse.py
│   │   ├── optim.py
│   │   ├── position.py
│   │   ├── rms_norm.py
│   │   ├── rope.py
│   │   └── swiglu_ffn.py
│   └── testing/
│       ├── __init__.py
│       └── gradcheck.py
├── scripts/
│   ├── bench_ops.py
│   ├── bench_scaling.py
│   └── train_tiny_demo.py
└── tests/
    └── test_gradcheck.py
```
