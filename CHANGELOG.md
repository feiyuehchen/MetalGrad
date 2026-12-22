# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] - 2026-12-23

### Added
- `ops.gated_delta`: the Gated DeltaNet recurrence as a Metal kernel with
  an adjoint kernel for the backward (state checkpointed every 16 steps).
  Over the chunked form in MLX ops: 1.7-3.2x forward, 1.6-2.1x forward +
  gradients, a third of the memory
- `finetune.models.qwen4_moe`: the Qwen4-MoE text model, loader for both
  checkpoint layouts, decoding in steps, LoRA. Logits within 3.1e-6 and
  gradients within 1.0e-3 (relative) of `transformers` 5.28.0.dev0 on a
  5-layer random configuration. Not run with released weights (123 GB)
- `scripts/bench_table.py` (every row of the README op table),
  `scripts/bench_gated_delta.py`; ruff configuration

### Changed
- `indexer_scores` is a Metal kernel (2.3-2.5x) and no longer
  differentiable; `impl="mx"` keeps the old behaviour
- `swiglu` / `geglu`: backward in one kernel, 1.8x / 2.2x over plain MLX
  autograd in training. It was at parity: MLX does not fuse an
  `mx.compile`d function inside `mx.grad`
- README op table and scaling table re-measured with interleaved timing;
  several v0.1 figures went down (RMSNorm kernel 2.6-3.8x -> 1.6-2.9x)
- `scripts/bench_scaling.py` measures the Metal kernels again (it had
  been timing `mx.fast` since v0.2)

### Verified
- Indexer counts in the static-cache form (2-D, negative prefix) against
  the reference: groups, tails, selections and masks identical

## [0.6.0] - 2026-12-23

### Added
- `ops.indexer`: the sparse-attention indexer of Qwen4.
  `compression_counts` / `packed_compression_counts`, `compression_groups`
  (key grouping with padding, packed rows and a tail for decoding in
  steps; differentiable), `indexer_scores`, `select_compression_indices`
  / `indexer_select` (token positions per query) and `indexer_mask` (the
  attention mask directly), `selection_mask`. The selection is one Metal
  kernel: 4.7-5.1x over the same arithmetic in MLX ops for the indices,
  6.1-7.6x for the mask (4096-8192 queries). Same groups, tails, sets
  and masks as `transformers` 5.28.0.dev0, including the
  `Qwen4MoeTextQSAIndexer` module
- `topk`: a kernel for k <= 8 on rows up to 1024 (per-lane insertion,
  then a merge; sorted output). The MoE router's top-8 of 256 goes from
  equal to `mx.argpartition` to 2.1-2.5x faster
- `ngram_ids(..., seq_idx=)` / `ngram_embedding(..., seq_idx=)`:
  packed-sequence boundaries, identical to the reference
- `scripts/bench_indexer.py`, `tests/test_indexer.py`;
  `scripts/bench_moe.py --experts`

### Changed
- `topk(impl="auto")` also uses a kernel for small k on short rows
- `topk_router(norm=True)` takes the softmax of the selected logits only
  (equal to renormalising the gathered probabilities)
- MoE dispatch measured at Qwen4's real width: 4.0x forward, 3.5x
  forward + gradient over the per-expert loop

## [0.5.0] - 2026-12-23

### Added
- `ops.moe_dispatch`: sparse MoE expert dispatch by bucketing the
  (token, expert) pairs into one padded batch; 5.1x over a per-expert
  loop (256 experts, 8 per token, 512 tokens, half of Qwen4's width).
  With `topk_router` and a shared expert it matches `transformers`'
  `Qwen4MoeTextSparseMoeBlock` to 7.6e-6
- `ngram_ids(..., context=)` / `ngram_embedding(..., context=)`: hashing
  a continuation given the previous tokens (decoding in steps)
- `scripts/bench_moe.py` (refuses to start below 15 % free memory),
  `tests/test_moe.py`

## [0.4.1] - 2026-12-23

Each Qwen4 component profiled and reworked (M3 Pro, interleaved min of 30).

### Changed
- `topk` kernel: 32 threads per row with SIMD-group sums instead of one
  serial thread per row. 512 of 2048: 2440 -> 880 us, 1.5x faster than
  `mx.argpartition` (2.1x at 16384 per row); equal at 256, 0.8x at 64
- `topk(impl="auto")` is the default: the kernel from 512 entries per
  row, `mx.argpartition` below; the MLX path no longer negates its input
- `ngram_ids`: one thread per n-gram order, 32-bit folded modulus for
  head sizes up to 2^24. 3.3-6.2x over MLX int64 ops (was 2x)
- `scripts/bench_topk_ngram.py`: interleaved timing with a dispatch
  floor; the 0.4.0 top-k figures were partly measurement noise

### Added
- `ngram_compact_rows`, `ngram_embedding_delta`, `ngram_merge_delta`:
  train only the touched rows of the n-gram table (4.3x over the dense
  table gradient at 3.2 M rows, independent of the table size)

## [0.4.0] - 2026-12-23

### Added
- `ops.ngram_ids`, `ops.ngram_embedding`, `ops.NGramHash`: the hashed
  n-gram embedding lookup of Qwen4-35B-A3B. Metal kernel for the 64-bit
  hash (2.0-2.2x over MLX int64 ops) and a fused hash + lookup kernel;
  ids identical to `transformers` 5.28.0.dev0 with the real config
- `ops.topk`, `ops.topk_router`: top-k along the last axis with
  gradients, `-inf` masking, and the MoE softmax router. Two
  implementations: `mx.argpartition` (default) and a radix-select Metal
  kernel (`impl="metal"`, 0.4-0.7x the speed, defined tie rule)
- `scripts/bench_topk_ngram.py`, `tests/test_topk_ngram.py` (126 -> 160 tests)

## [0.3.0] - 2026-12-22

Looped transformers and a 2026 speech model for the fine-tuning stack,
and a RoPE fix found by loading real checkpoints. Checks on real weights:
Apple M3 Pro, 18 GB, macOS 15.8.5, mlx 0.31.2, mains power.

### Fixed
- **RoPE wrappers rotated by the wrong angles.** `mx.fast.rope(freqs=)`
  takes reciprocal frequencies; `rope_standard`, `rope_linear_pi`,
  `rope_ntk_aware`, `rope_yarn` and `rope_llama3` passed the frequencies
  themselves, so the angle was position / θ instead of position · θ. Every
  pretrained model loaded through `finetune.models.CausalLM` was affected
  (Ouro-1.4B: loss 6.90 before, 1.12 after, on the same sentence). The
  frequency table is now always float32
- `train_sft` saved adapters only on a validation improvement, so a run
  without validation data ended with nothing on disk; the final adapters
  are now saved in that case
- `load_tokenizer` no longer passes `trust_remote_code=True`; a repository
  with its own config class falls back to its `tokenizer.json`

### Added
- `finetune.models.LoopedCausalLM`: prelude, weight-shared loop block,
  coda; `n_loops=` override, per-loop states, Ouro-style early-exit gate
  and `exit="expected"` logits
- `finetune.lora.LoopLoRALinear`, `apply_loop_lora`: one adapter per loop
  on a shared frozen weight (plain or quantized)
- `finetune.models.loopify`: tie a run of layers of a standard LM into a
  looped block, adapters initialised from the truncated SVD of each tied
  layer's residual; exact at full rank
- `finetune.models.load_ouro` (`ByteDance/Ouro-1.4B`): matches the
  upstream implementation in bf16 (loss 1.1211 against 1.1186)
- `finetune.models.qwen3_tts`: the Qwen3-TTS 12 Hz talker and code
  predictor, `load_qwen3_tts`, `collate` / `tts_batches`, `tts_loss`,
  `export_checkpoint`; losses equal the upstream package's to 6 digits in
  float32
- `ModelConfig.qk_norm`, `ModelConfig.sandwich_norm`;
  `CausalLM.hidden_from_embeds`
- `train_sft(loss_fn=, batch_fn=)`; `data.load_text_dataset`
- `scripts/finetune_looped.py`, `scripts/finetune_tts.py`,
  `scripts/prepare_qwen3_tts_data.py`
- `tests/test_rope.py`, `tests/test_looped.py`, `tests/test_tts.py`
  (82 → 126 tests)

### Changed
- New-model loaders (`load_ouro`, `load_qwen3_tts`) require every
  checkpoint tensor to map to a parameter and the reverse. `load_model`
  still loads non-strictly

## [0.2.0] - 2026-12-22

A review of v0.1 against MLX's own fused ops, and the features that
followed from it. Numbers: Apple M3 Pro, 18 GB, macOS 15.8.5, mlx 0.31.2,
mains power, FP32 (`scripts/bench_vs_mlx_fast.py`).

### Added
- `differentiable(reference=..., argnums=...)`: derive the backward from an
  implementation of the same function in mx ops (`mx.vjp`), instead of
  writing `.vjp` by hand
- `metalgrad.testing.vjp_check(op, reference, inputs)`: outputs and
  gradients against an mx reference under a random cotangent
- `cross_entropy` / `cross_entropy_per_token`: `ignore_index`,
  `label_smoothing`, `reduction` ("mean" / "sum" / "none"), `(..., V)`
  logits with `(...)` labels of any integer dtype. Forward + backward
  1.9–2.5x over `mlx.nn.losses.cross_entropy` at `(1024, 32000)`
- `rms_norm(..., impl=)` / `layer_norm(..., impl=)`: `"fast"` (default,
  `mx.fast.*`) or `"metal"` (the v0.1 kernels); `layer_norm` accepts
  `weight=None, bias=None` on the fast path
- `metalgrad.finetune`: QLoRA (int4 / int8) with SFT, DPO and PPO trainers
  and `scripts/finetune_{sft,dpo,ppo}.py`
- `CausalLM.gradient_checkpointing` (`mx.checkpoint` per block), driven by
  `SFTConfig.gradient_checkpointing`: identical gradients; peak memory
  981–1069 MB → 683–702 MB and step 76 → 96 ms on a 12-layer toy model
- `finetune.data.IGNORE_INDEX`; `batch_iterator` pads label keys with it
- `scripts/bench_vs_mlx_fast.py`: every op against the best MLX formulation
- Tests: 82 (from 44) under `pytest`; new files for the cross-entropy
  options, `differentiable(reference=)` / norm paths / half precision, and
  the fine-tuning stack on a random 2-layer model
- `LICENSE` (MIT, as the README already stated)

### Changed
- `rms_norm` and `layer_norm` now call `mx.fast.rms_norm` /
  `mx.fast.layer_norm`. The Metal kernels were at 0.85–0.95x of those on
  the forward and 0.29–0.38x on forward + backward; the v0.1 speedups
  (2.6–6.8x) were measured against an unfused mx chain only
- `group_norm` and `adaln`: backward through `mx.fast.layer_norm`'s native
  VJP; forward + backward 2.2x / 2.7x faster than v0.1, at parity with the
  best mx composition, forward still 2.2x / 1.8x ahead of it. Shapes the
  kernel does not take use the `mx.fast.layer_norm` formulation
- Cross-entropy losses are float32 for FP16 / BF16 logits (gradients keep
  the logits dtype)
- Runtime dependencies are `mlx` and `numpy` only. `torch`, `pandas`,
  `tabulate` and `pyobjc*` were never imported and are gone;
  `transformers`, `datasets`, `huggingface-hub` moved to the `finetune`
  extra (`uv sync --extra finetune`)
- `finetune.models.load_model` looks for the hub cache in `HF_HUB_CACHE`,
  then `HF_HOME/hub`, then `~/.cache/huggingface/hub`

### Fixed
- `cross_entropy` with a label outside `[0, V)` read the logits buffer out
  of bounds; such a row now has loss 0 and gradient 0
- SFT masked label id 0 as padding, dropping real tokens with id 0 from the
  loss; padding is now `IGNORE_INDEX`
- DPO log-probs in a padded batch included the padded positions
- PPO: the value head received no gradient; `eos_token_id` was hardcoded
- SFT: gradient accumulation kept only the last micro-batch's gradients
- DPO: labels were shifted twice
- LoRA adapters were FP32 on a half-precision base (promoting the whole
  forward); `load_lora` failed under strict loading; `save_lora` failed
  when the target directory did not exist
- `estimate_training_memory_mb` applied the quantization discount twice
- `ModelConfig`: an explicit `head_dim` in `config.json` was ignored; Qwen2
  q/k/v projections had no bias
- `differentiable(reference=)` keeps the slot of an integer-array argument
  (MLX drops `None` gradients and re-aligns the rest; documented in
  `differentiable.py` and the README)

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

[Unreleased]: https://github.com/feiyuehchen/MetalGrad/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/feiyuehchen/MetalGrad/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/feiyuehchen/MetalGrad/releases/tag/v0.1.0
