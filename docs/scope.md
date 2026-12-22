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

## v0.2 — shipped

1. **Baseline corrected.** Every op is measured against the best MLX
   formulation (`scripts/bench_vs_mlx_fast.py`), not only an unfused mx
   chain. Consequences: `rms_norm` / `layer_norm` are re-exports of
   `mx.fast.*` (kernels kept behind `impl="metal"`); `group_norm` /
   `adaln` keep the kernel forward and take their backward from
   `mx.fast.layer_norm`.
2. **`differentiable(reference=...)`** — backward derived from an mx-ops
   implementation; `testing.vjp_check` to verify any op against one.
3. **Cross-entropy options** — `ignore_index`, `label_smoothing`,
   `reduction`, N-D logits, bounds-safe labels, float32 loss.
4. **`metalgrad.finetune`** — QLoRA + SFT / DPO / PPO for small causal
   LMs, with gradient checkpointing. This is an application of the ops,
   kept inside the package so the ops are exercised by a real training
   loop; it is not a general training framework.

## v0.3 — shipped

1. **RoPE fix.** The wrappers passed angular frequencies where
   `mx.fast.rope` expects their reciprocal; every variant is now tested
   against a NumPy rotation.
2. **Looped transformers** — `LoopedCausalLM`, per-loop LoRA
   (`LoopLoRALinear`), `loopify` (standard LM → looped, SVD-initialised
   adapters) and `load_ouro`; `scripts/finetune_looped.py`.
3. **Qwen3-TTS talker** — the codec-token TTS LM and its code predictor,
   strict loading, the inference-consistent training layout, LoRA, and
   export to the upstream checkpoint format; `scripts/finetune_tts.py`.
   The speech tokenizer and speaker encoder stay in the upstream PyTorch
   package (`scripts/prepare_qwen3_tts_data.py` calls it).
4. Both were checked against the upstream implementations on downloaded
   checkpoints; the test suite itself still needs no download.

## v0.4 — shipped

- **Qwen4 building blocks**: `topk` / `topk_router` and the hashed
  n-gram embedding (`ngram_ids`, `ngram_embedding`), checked against the
  reference implementation with the real config. The model itself
  (123 GB) is out of reach of the development machine and is not ported.

## v0.6 — shipped

- **Qwen4, the remaining pieces as ops**: MoE dispatch (v0.5), the
  sparse-attention indexer (key grouping, fused selection and mask
  kernels), a small-k top-k kernel for the router, packed sequences in
  the n-gram hash. All compared with the reference implementation
  without weights.

## v0.7 — shipped

- **Qwen4-MoE text model** on the ops above, plus the gated delta rule
  (linear attention) with a kernel for each direction. Verified on small
  random configurations; the 123 GB checkpoint does not fit here.

## Later (not committed)

- PyTorch + MPS backend via `torch.autograd.Function`, sharing the
  same Metal source as the MLX path.
- A fused Metal backward for the norm kernels (the only way
  `impl="metal"` could beat `mx.fast.*` in training).
- More ops driven by downstream model needs.
- MLX ports of the Qwen3-TTS speech tokenizer and speaker encoder, and
  generation, so the speech path needs no PyTorch step.
- Distillation from the original model for `loopify` (today it only
  trains on the task loss).

## Hard OUT-OF-SCOPE (permanent)

- CUDA / Linux / x86. Apple Silicon only.
- Sharing source with `conv1d_for_apple_silicon`. Independent repo.
- Higher-order derivatives (`mx.grad(mx.grad(...))`).
- Forward-mode autodiff (JVP).
- A general optimizer / dataloader / training-loop framework — this
  is a kernel library. `metalgrad.finetune` is the one worked
  application (v0.2), not a framework.
- Inference-only paths — those belong in sister repos.
- Non-differentiable ops (quantization, `argmax`).

## Success criteria (v0.1 — all met)

| | Target | Status |
|---|---|---|
| Correctness | all ops `gradcheck` passes (rtol 1e-2, atol 1e-2) | Done |
| VJP exactness | every op's VJP matches `mx.grad` of an `mx`-only reference forward to FP32 precision (rel err < 1e-5) | Done |
| Forward speed | >= 1.5x over `mx.{op}` baseline on representative shape | Done (up to 6.8x) against an unfused mx chain; see v0.2 item 1 for the comparison with `mx.fast.*` |
| Backward speed | not slower than `mx.grad` baseline | Done |
| End-to-end | tiny ConvNeXt train loop runs 50 steps, loss monotonically decreases | Done |

## Layout

```
MetalGrad/
├── pyproject.toml, uv.lock, LICENSE
├── README.md, CHANGELOG.md
├── docs/scope.md
├── src/metalgrad/
│   ├── differentiable.py        # @differentiable, reference-derived VJP
│   ├── ops/                     # one module per op family
│   ├── testing/gradcheck.py     # gradcheck, vjp_check
│   └── finetune/                # lora, data, sft, dpo, ppo, memory,
│                                # models/{transformer,looped,qwen3_tts,loader,config}
├── scripts/
│   ├── bench_ops.py             # vs an unfused mx chain
│   ├── bench_scaling.py
│   ├── bench_vs_mlx_fast.py     # vs the best MLX formulation
│   ├── train_tiny_demo.py
│   ├── finetune_{sft,dpo,ppo}.py
│   ├── finetune_looped.py       # Ouro, or --loopify on a standard LM
│   ├── finetune_tts.py          # Qwen3-TTS talker LoRA + export
│   └── prepare_qwen3_tts_data.py  # runs under the upstream qwen-tts package
└── tests/
    ├── test_gradcheck.py
    ├── test_cross_entropy_options.py
    ├── test_differentiable_reference.py
    ├── test_finetune.py
    ├── test_rope.py
    ├── test_looped.py
    └── test_tts.py
```
