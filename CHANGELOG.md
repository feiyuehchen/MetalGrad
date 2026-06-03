# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-03

First SemVer-compliant release. Consolidates the 0.0.x development series
(v0.0.1–v0.0.9) into a single milestone. The v0.1 scope from `docs/scope.md`
is fully met and exceeded (30+ ops shipped vs. the original 5 planned).

### Added
- **Core wrapper**: `@differentiable` decorator over `mx.custom_function`
- **Gradient testing**: `metalgrad.testing.gradcheck` (finite-difference + VJP-vs-reference)
- **Norm ops**: `rms_norm` (2.6–3.8x), `layer_norm` (3.0–6.8x), `group_norm` (1.3–4.0x)
- **Activations**: `swiglu` (2.33x), `geglu` (6.51x), `squared_relu` (1.76x)
- **Losses**: `cross_entropy` (1.88x fwd+bwd), `kl_div_logits` (3.35x fwd), `mse`, `l1_loss` (1.48x), `smooth_l1_loss`, `cosine_loss`
- **Modulation**: `adaln` (1.8–6.0x) for DiT / FCDM
- **Linear / conv**: `matmul`, `conv1d`, `conv2d`, `depthwise_conv2d` (thin re-exports — mx is already optimal)
- **Attention**: `attention` (re-export of `mx.fast.scaled_dot_product_attention`)
- **RoPE variants**: `rope_standard`, `rope_linear_pi`, `rope_ntk_aware`, `rope_yarn`, `rope_llama3` + frequency builders
- **Training utilities**: `adamw_step` (3.80x), `ema_update`, `clip_grad_norm`
- **Position encoding**: `sinusoidal_pe`
- **Convenience FFN**: `swiglu_ffn`, `stack_gate_up`
- **Normalization**: `l2_normalize`
- **dtype support**: all kernels work on FP32, FP16, and BF16
- Scaling benchmarks (`scripts/bench_scaling.py`)
- End-to-end training demo (`scripts/train_tiny_demo.py`)

### Changed
- `l1_loss` backward uses mx native autograd instead of custom VJP (was 3x slower)

---

### Pre-release development log (0.0.x series)

The following is a summary of the 0.0.x commits that led to this release.
These commits did not use git tags or Conventional Commits, and are
documented here for historical reference.

| Commit | Label | Highlights |
|--------|-------|------------|
| `8156c19` | v0.0.1 | Framework foundation — `@differentiable` + 2 ops |
| `10937b7` | v0.0.1 | 6 ops with explicit VJP, all gradcheck passing |
| `8ee7f3c` | v0.0.1 | End-to-end training demo passes |
| `49de4fc` | v0.0.2 | Fused Metal kernels for rms_norm + layer_norm, +3 activations |
| `01d2e4c` | v0.0.3 | Speed optimisation: strip no-speedup wrappers + fused VJPs |
| `717f3fd` | v0.0.4 | Scaling bench + swiglu_ffn + attention investigation |
| `869b43d` | v0.0.5 | Fused cross_entropy (1.88x fwd+bwd) + RoPE investigation |
| `8490baa` | v0.0.6 | mse, kl_div_logits (3.35x), 5 RoPE variants |
| `5c721ff` | v0.0.7 | AdaLN (5.95x at DiT-XL) + fused AdamW step (3.80x) + EMA + grad-clip |
| `98267dc` | v0.0.8 | dtype-agnostic kernels — FP32 / FP16 / BF16 |
| `7656ea6` | v0.0.9 | group_norm, l1_loss, smooth_l1_loss, cosine_loss, l2_normalize, sinusoidal_pe |

[Unreleased]: https://github.com/feiyuehchen/MetalGrad/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/feiyuehchen/MetalGrad/releases/tag/v0.1.0
