# MetalGrad

**Differentiable Metal kernels for Apple Silicon training.**

Custom Metal kernels written via `mx.fast.metal_kernel` don't auto-generate
backward passes — calling `mx.grad` on one raises `Primitive::vjp Not
implemented for CustomKernel`. That makes every hand-written fast kernel
inference-only, which is fine for serving but blocks training.

MetalGrad fixes this by pairing a fast forward (Metal kernel, `mx.fast.*`
call, or pure mx ops) with an explicit `.vjp` written in mx ops. The
result behaves like a regular MLX op under `mx.grad`.

```python
import mlx.core as mx
from metalgrad import differentiable

@differentiable
def my_op(x, w):
    return _my_metal_kernel(x, w)        # whatever fast forward you have

@my_op.vjp
def _(primals, cotangent, output):
    x, w = primals
    gy = cotangent
    gx = mx.matmul(gy, mx.swapaxes(w, -1, -2))     # backward in mx ops
    gw = mx.matmul(mx.swapaxes(x, -1, -2), gy)
    return gx, gw

def loss(x, w): return mx.sum(my_op(x, w) ** 2)
gx, gw = mx.grad(loss, argnums=(0, 1))(x, w)        # works
```

The forward stays fast (custom Metal). The backward stays correct
(plain mx ops). You ship one op that works in both inference and training
without losing autograd.

If the op also has a plain-mx implementation, the backward can be derived
from it instead of written by hand:

```python
@differentiable(reference=my_op_mx)      # backward = mx.vjp of my_op_mx
def my_op(x, w):
    return _my_metal_kernel(x, w)
```

Only the gradient graph of `my_op_mx` is evaluated in the backward, not its
output. `group_norm` and `adaln` are built this way: Metal forward, backward
through `mx.fast.layer_norm`'s native VJP.

**One MLX rule to know when writing `.vjp` by hand.** MLX drops `None`
entries from the returned gradients and matches the rest to the *array*
arguments in order. `None` is safe for a Python scalar and for trailing
array arguments (integer labels passed last). For an array argument that is
followed by one with a gradient, return `mx.zeros_like(arg)`: with `None`
the later gradients land on the wrong argument and nothing raises.
`differentiable(reference=...)` does this for you.

## Pre-built ops

```python
from metalgrad.ops import (
    # core layers (norms + linear + conv + attention)
    matmul, conv1d, conv2d, depthwise_conv2d,
    rms_norm, layer_norm, attention,
    # DiT / FCDM modulation
    adaln,
    # activations
    swiglu, geglu, squared_relu,
    # losses
    cross_entropy, mse, kl_div_logits,
    # FFN blocks (convenience APIs)
    swiglu_ffn, stack_gate_up,
    # RoPE variants (freqs builders + thin wrappers around mx.fast.rope)
    rope_standard, rope_linear_pi, rope_ntk_aware, rope_yarn, rope_llama3,
    # training-side fused kernels (not part of the autograd graph)
    adamw_step, ema_update, clip_grad_norm,
    # HuBERT / data2vec / sylber speech stack
    group_norm,
    l1_loss, smooth_l1_loss, cosine_loss, l2_normalize,
    sinusoidal_pe,
)
```

| op | Forward | Forward + backward | Technique |
|---|---:|---:|---|
| `rms_norm` | 1.0× | 1.0× | re-export of `mx.fast.rms_norm` since v0.2 (see [Against MLX's own fused ops](#against-mlxs-own-fused-ops)). `impl="metal"` selects the kernel: 1.6–2.9× over an unfused mx chain, but 0.81–0.95× of `mx.fast.rms_norm` forward and 0.35× forward + backward |
| `layer_norm` | 1.0× | 1.0× | re-export of `mx.fast.layer_norm` since v0.2. `impl="metal"` selects the kernel: 2.3–6.9× over an unfused mx chain, 0.76–0.96× of `mx.fast.layer_norm` forward and 0.29× forward + backward |
| **`swiglu`** | **1.8×** | **1.8×** | forward `mx.compile`-fused `silu(a) * b`; backward one kernel for both gradients since v0.7 (before: no gain in training) |
| **`geglu`** | **5.0×** | **2.2×** | as `swiglu`, with the tanh form of GELU |
| **`squared_relu`** | **1.4×** | **1.8×** | `mx.compile`-fused `max(x, 0)²` |
| **`cross_entropy`** | 0.98×‡ | **1.7×** | one-pass online softmax (Welford-style) forward + streaming fused-grad backward; (2.13× against `mlx.nn.losses.cross_entropy`). Options since v0.2: `ignore_index`, `label_smoothing`, `reduction`, `(..., V)` logits |
| **`kl_div_logits`** | **3.4×** | **3.2×** | two parallel online-softmax passes (pred & target) in one kernel + streaming fused-grad backward writing `(softmax(pred) − softmax(target))/N` directly |
| **`mse`** | 1.3× | 1.0× | `mx.compile`-fused `mean((p − t)²)` with closed-form `2(p − t)/N` VJP — useful as named API for regression / diffusion training |
| **`adaln`** | **2.2×** (1.8–2.2× over `mx.fast.layer_norm` + modulation, v0.2) | parity with the mx.fast composition | affineless LayerNorm + `(1 + scale[batch, c]) · norm + shift[batch, c]` — DiT / FCDM block's per-batch modulation. Win grows with model size: DiT-XL `(B=4, T=1024, C=1152)` measured 5.95× over the unfused chain in v0.1, not re-measured. Backward since v0.2: `mx.vjp` through `mx.fast.layer_norm`; forward + backward measured 2.7× faster than v0.1 at `(4,1024,1152)` |
| **`adamw_step`** | **4.4×** (per-tensor) | — (no VJP; optimizer kernel) | fused AdamW: `(param, grad, m, v) → (new_param, new_m, new_v)` in one pass. Every training step uses this |
| `ema_update` | 1.9× | — | `α · ema + (1 − α) · param`. `mx.compile`-fused; the gain is over the uncompiled expression |
| `clip_grad_norm` | 1.0× | — | global L2 norm over a list of grad tensors + scale. One pass per grad tensor |
| **`group_norm`** | **2.4×** (2.2–3.3× over `mx.fast.layer_norm` on the grouped view, v0.2) | parity with the mx.fast composition | TG-cooperative reduction over `C/num_groups` channels per (B, T) row. Used by HuBERT / WavLM / data2vec feature extractors. Kernel needs `C/num_groups` divisible by 32; other shapes use `mx.fast.layer_norm` on the grouped view. Backward since v0.2: `mx.vjp` through that formulation; forward + backward measured 2.2× faster than v0.1 at `(4,512,1024)` |
| **`l1_loss`** | 1.3× | 1.0× | `mean(|p − t|)`, mx.compile-fused fwd; mx native autograd for bwd |
| `smooth_l1_loss` β=1 | 0.97× | 1.0× | Huber loss with quadratic region — parity (mx.where chain is already optimal) |
| **`smooth_l1_loss` β=0** | 1.2× | 1.3× | data2vec's `loss_beta=0` default (= `0.5·MSE`). mx.compile fuses |
| `cosine_loss` | 1.0× | 1.0× | `1 − mean(cos_sim(a, b))`. Parity — mx.compile boundary on the chain |
| `l2_normalize` | 1.0× | 1.0× | unit L2 norm along last axis. Parity (noise) |
| `sinusoidal_pe(T, D)` | builder, no autograd | — | classical absolute positional encoding builder. Fills the `mx.fast.rope` gap for absolute PE |
| `matmul`, `conv1d`, `conv2d`, `depthwise_conv2d` | 1.0× | 1.0× | thin re-exports — mx is already MPSGraph-tuned with `simdgroup_matrix` MMA |
| `attention` | 1.0× | 1.0× | thin re-export — `mx.fast.scaled_dot_product_attention` is already FlashAttention-style (1.6–3.9× over manual SDPA) |
| `rope_standard` / `rope_linear_pi` / `rope_ntk_aware` / `rope_yarn` / `rope_llama3` | 2.9× (via `mx.fast.rope`) | autograd via mx | thin wrappers around `mx.fast.rope`; each variant supplies a different frequency table to the same underlying fused rotation kernel |

Benched on M3 Pro, FP32. Norm ops at `(4, 512, 1024)`; activations at
`(4, 512, 2048)`; losses at `(N=1024, V=32000)`. Every op passes
`gradcheck` with `rel_err < 1e-5` (or `1e-4` for compound losses) vs
the mx reference VJP.

**What the baseline is.** Unless a cell says otherwise, the speedups above
are against an *unfused chain of mx ops* (`scripts/bench_table.py`,
re-measured for v0.7: variants interleaved, min of 15, mains power,
desktop in use; repeated runs move a ratio by up to about 20 %). The
v0.1 figures were higher for some rows (RMSNorm 2.6–3.8×, SwiGLU 2.33×,
GeGLU 6.51×) and came from sequential timing. For the norms and cross-entropy MLX has something better than
that chain, and the next section measures against it.

### Against MLX's own fused ops

MLX ships `mx.fast.rms_norm` and `mx.fast.layer_norm` (fused, with native
backwards) and `mlx.nn.losses.cross_entropy`. `scripts/bench_vs_mlx_fast.py`
compares each metalgrad op with the best MLX formulation. Apple M3 Pro,
18 GB, macOS 15.8.5, mlx 0.31.2, mains power, FP32, min of 8 runs, in µs
(ratio > 1 means metalgrad is faster):

| case | metalgrad | MLX best | ratio |
|---|---:|---:|---:|
| `rms_norm(impl="metal")` fwd `(4,512,1024)` | 328 | 282 | 0.86× |
| `rms_norm(impl="metal")` fwd + bwd | 2291 | 808 | 0.35× |
| `layer_norm(impl="metal")` fwd `(4,512,1024)` | 284 | 241 | 0.85× |
| `layer_norm(impl="metal")` fwd + bwd | 2870 | 846 | 0.29× |
| `group_norm` G=8 fwd `(4,512,1024)` | 291 | 639 | **2.20×** |
| `group_norm` G=8 fwd + bwd | 1703 | 1686 | 0.99× |
| `adaln` fwd `(4,512,1024)` | 366 | 643 | **1.76×** |
| `adaln` fwd + bwd | 2026 | 1854 | 0.92× |
| `cross_entropy` fwd `(1024,32000)` | 1344 | 1291 | 0.96× |
| `cross_entropy` fwd + bwd | 4499 | 9598 | **2.13×** |
| `cross_entropy` `label_smoothing=0.1` fwd + bwd | 4567 | 11196 | **2.45×** |
| `cross_entropy` `ignore_index` fwd + bwd | 4764 | 9202 | **1.93×** |
| `cross_entropy` `ignore_index` + smoothing fwd + bwd | 4601 | 11665 | **2.54×** |

What follows from it:

- **RMSNorm / LayerNorm**: the Metal kernels do not beat `mx.fast.*`
  forward, and their `mx.compile` backward is about 3× slower than the
  native one. So since v0.2 `rms_norm` and `layer_norm` call `mx.fast.*`,
  by the design principle below; the kernels stay behind `impl="metal"` as
  the worked example of the pattern.
- **GroupNorm / AdaLN**: MLX has no fused version, the kernel forward wins
  (2.2× and 1.8× here), and the backward now goes through
  `mx.fast.layer_norm`'s VJP, so training cost equals the best mx
  composition (within the ±10 % run-to-run spread of this bench) while
  inference and evaluation keep the forward win.
- **Cross-entropy**: forward is at the bandwidth limit either way; the
  streaming backward is where the 1.9–2.5× comes from. The win needs an
  LM-sized problem: at `(256, 8000)` the same bench shows parity
  (0.8–1.2×).

‡ The forward for cross_entropy is one pass over `logits`, which is
exactly what `mx.logsumexp` does. There's no bandwidth left to take.
The win is the backward, where mx materialises a full `(N, V)` softmax
tensor while we stream the gradient directly.

**Design principle.** An op only ships wrapped with `@differentiable`
when there is a real forward speedup over `mx.{op}`. For ops where
`mx` is already optimal — matmul, conv, attention, RoPE — `metalgrad.ops`
is a thin re-export. Wrapping a no-win op costs ~2× on the backward
without any forward gain, so we don't.

## How the speedups work

Each fast op uses one or more of the following techniques, all chosen
so the result still participates in `mx.grad`.

(Techniques 1, 2 and 6 describe the norm kernels. For RMSNorm / LayerNorm
they are what `impl="metal"` runs; the default path is `mx.fast.*`, which
applies the same ideas inside MLX. GroupNorm and AdaLN use 1 and 2 in
their default forward.)

**1. Threadgroup-cooperative SIMD reductions.** A norm op (RMSNorm,
LayerNorm) reads every element of a row, computes a sum, and writes a
result. The naive `mx` implementation has the sum become a materialised
tensor (`mx.mean(x, ...)`), then a separate kernel reads it back. We
collapse the whole row into one threadgroup of 32 threads, accumulate
locally, and reduce across the SIMD in a single shuffle pass
(`simd_sum`). One read of `x`, one write of `y` — and no intermediate
buffers in DRAM.

**2. Register-tiled streaming.** Each thread loads its slice of `x` into
a local register array on first touch. LayerNorm needs two reductions
(mean, variance) and a final write — all three operate on the
register-held values. A previous version re-read `x` for each pass and
wasted 2× the input bandwidth.

**3. Online softmax (Welford-style log-sum-exp).** Cross-entropy reads
50k+ vocabulary logits per row. The textbook softmax is two passes
(max, then sum-exp); the online version maintains running `(m, s)` in a
numerically-stable update and finishes in one pass. We use it for the
forward; for cross-SIMD combine we use `simd_shuffle_xor` to
tree-reduce `(m, s)` pairs.

**4. Backward = recompute, don't materialise.** mx implements the
cross-entropy gradient by materialising a `(N, V)` softmax tensor and
subtracting a one-hot. Our backward kernel streams over `logits`,
recomputes `(max, sum)` per row, and writes `(softmax − 1{j == label}) / N`
directly into the gradient buffer. One read, one write — no
intermediate softmax tensor at all. This is the kernel that gives us
the 1.7–1.9× combined forward+backward win.

**5. `mx.compile` fusion for pure-elementwise ops.** MLX's own
compiler will fuse a chain of elementwise ops into a single dispatched
kernel. Empirically `mx.compile(lambda a, b: silu(a) * b)` beats a
hand-rolled `mx.fast.metal_kernel` doing the same thing — the MLX
runtime has lower wrapper overhead than the FFI path. For ops like
SwiGLU / GeGLU / SquaredReLU we let MLX do the heavy lifting and just
attach an explicit VJP.

**6. Closed-form `mx.compile`-fused backward.** Where the forward uses
a custom Metal kernel (RMSNorm, LayerNorm), the corresponding VJP is a
hand-derived closed form (e.g. the canonical LayerNorm gradient
`(1/C) · inv · (C·gn − Σgn − ñ·Σgn·ñ)`) wrapped in `mx.compile`. The
backward is a short closed form, not a generic chain-rule unrolling
through `mx.vjp`. **Caveat:** inside `mx.grad` MLX runs an `mx.compile`d
function uncompiled, so this chain is fused only when the whole training
step is wrapped in `mx.compile`. Where that matters the backward is a
Metal kernel instead, which is one dispatch in either case: cross-entropy,
KL, SwiGLU, GeGLU, the gated delta rule.

**7. Strip wrappers when they don't pay rent.** For ops where the mx
baseline is already at hardware peak — matmul (MPSGraph + simdgroup
MMA), attention (FlashAttention-style), RoPE (already fused) — wrapping
with `@differentiable` adds backward overhead and zero forward upside.
We re-export these as plain Python functions calling mx, so callers
pay nothing.

**8. What we tried that didn't pay off** (documented so future work
doesn't repeat the experiment): a naive K=7 depthwise Conv2d kernel
loses to MPSGraph by 2–3× because MPSGraph uses TG-shared input
tiling. A FlashAttention reimplementation has no upside because
`mx.fast.scaled_dot_product_attention` already does it. Float4
vectorised loads on the norm kernels are within noise — Apple GPU is
bandwidth-bound on these shapes, not instruction-bound, so packing
loads doesn't help.

## Scaling

Speedups over the unfused mx chain widen with workload size, because the
chain's intermediate-tensor multi-pass cost grows linearly while a
single-read single-write fused kernel stays constant. From
`scripts/bench_scaling.py`, for the `impl="metal"` kernels (`mx.fast.*`
is a fused kernel too, and as fast or faster: table above):

| shape | data | `rms_norm` | `layer_norm` |
|---|---:|---:|---:|
| `(4, 512, 1024)` | 8 MB | 1.64× | 3.98× |
| `(8, 512, 2048)` | 34 MB | 2.73× | 5.34× |
| `(4, 2048, 2048)` | 67 MB | 2.70× | 6.48× |
| `(8, 1024, 4096)` | 134 MB | **2.91×** | **6.85×** |

At the largest shape the kernels move 84–91 GB/s, 56–61 % of the 150 GB/s
theoretical peak; `mx.fast.*` is 10–12 % faster still. (Re-measured for
v0.7, interleaved.)

## Prior art & acknowledgements

None of the acceleration techniques here are original to MetalGrad. They are
well-established methods from the CUDA / Triton training-kernel world, and this
project is a *port + curated packaging* of them for Apple Silicon (MLX / Metal),
not a new algorithm. Credit where it is due:

- **Online / streaming softmax** (the single-pass running-`(max, sum)`
  recurrence in `cross_entropy.py`) — Milakov & Gimelshein, *Online normalizer
  calculation for softmax*, NVIDIA, 2018
  ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867), Algorithm 3). Also the
  basis of FlashAttention.
- **Fused cross-entropy without a materialized `(N, V)` logits/softmax tensor**
  — Apple's *Cut Cross-Entropy* (CCE),
  [arXiv:2411.09009](https://arxiv.org/abs/2411.09009) (ICLR 2025 Oral;
  [apple/ml-cross-entropy](https://github.com/apple/ml-cross-entropy));
  LinkedIn's [Liger Kernel](https://github.com/linkedin/Liger-Kernel)
  fused-linear-cross-entropy
  ([arXiv:2410.10989](https://arxiv.org/abs/2410.10989)); and the OpenAI Triton
  [fused-softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html).
- **Fusing memory-bound norm / activation ops into one read-once / write-once
  kernel** — NVIDIA [Apex](https://github.com/NVIDIA/apex) `FusedLayerNorm` /
  `FusedRMSNorm`, the Triton
  [LayerNorm tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html),
  Liger Kernel, and XLA producer–consumer operator fusion.
- **Recompute-in-backward** (stream the gradient instead of storing softmax) —
  activation / gradient checkpointing, Chen et al. 2016
  ([arXiv:1604.06174](https://arxiv.org/abs/1604.06174)); and FlashAttention's
  recompute-in-backward, Dao et al. 2022
  ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)).
- **Warp / SIMD-group tree reduction** (`simd_shuffle_xor` butterfly) — the
  Metal equivalent of NVIDIA's long-standing warp-shuffle primitives
  (`__shfl_xor`).
- **The fast kernels we re-export** (`mx.fast.rope`,
  `mx.fast.scaled_dot_product_attention`, and the `mx.fast.metal_kernel`
  primitive itself) are all from [MLX](https://github.com/ml-explore/mlx)
  (Apple, 2023).

**What is actually MetalGrad's own contribution is engineering integration, not
algorithms:** the `@differentiable` / `.vjp` wrapper that pairs a fast custom
`mx.fast.metal_kernel` forward with a hand-written backward so the op is usable
under `mx.grad` for training (MLX otherwise raises `Primitive::vjp Not
implemented for CustomKernel` on a raw custom kernel), plus the curated bundle
of these known kernels as a training-ready op set for Apple Silicon.

## Cross-entropy options

```python
from metalgrad.ops import cross_entropy, cross_entropy_per_token

loss = cross_entropy(logits, labels)                      # (..., V) logits, (...) int labels
loss = cross_entropy(logits, labels, ignore_index=-100)   # padding: no loss, no gradient,
                                                          # not in the mean's denominator
loss = cross_entropy(logits, labels, label_smoothing=0.1)
per  = cross_entropy(logits, labels, reduction="none")    # or "sum"
nll  = cross_entropy_per_token(logits, labels, ignore_index=pad_id)   # (B, T) for DPO / PPO
```

- `label_smoothing` has the `mlx.nn.losses.cross_entropy` /
  `torch.nn.CrossEntropyLoss` definition; the sum over the row it needs is
  accumulated in the same single pass as the online softmax.
- `ignore_index` may be negative (`-100`) or a real token id (the pad id).
  With every position ignored the mean is 0, not NaN.
- A label outside `[0, V)` never indexes the logits buffer: that row gets
  loss 0 and gradient 0. v0.1 read past the end of the row in this case.
- The loss is float32 whatever the logits dtype, so a sum over a long
  FP16 / BF16 sequence cannot saturate; the gradient keeps the logits dtype.

## Fine-tuning small LLMs (`metalgrad.finetune`)

QLoRA (int4 / int8 base, LoRA adapters) with three trainers built on the
ops above, for Llama / Qwen2-style causal LMs (GQA + RoPE + SwiGLU +
RMSNorm), plus [looped transformers](#looped-transformers-finetunemodelslooped)
and a [codec-token speech model](#speech-qwen3-tts-finetunemodelsqwen3_tts):

```bash
uv sync --extra finetune          # tokenizers + datasets, for the scripts only
uv run python scripts/finetune_sft.py --model <hf-id-or-path> --dataset tatsu-lab/alpaca --bits 4
uv run python scripts/finetune_dpo.py --model <hf-id-or-path> --dataset <preference-set>
uv run python scripts/finetune_ppo.py --model <hf-id-or-path>      # pipeline check, heuristic reward
```

| piece | what it does |
|---|---|
| `finetune.models.load_model` | reads a local directory or the Hugging Face hub cache (`HF_HUB_CACHE`, `HF_HOME/hub`, then `~/.cache/huggingface/hub`); never downloads |
| `finetune.lora` | `apply_lora`, `save_lora`, `load_lora`, `merge_lora`; adapters take the base layer's compute dtype |
| `finetune.sft.train_sft` | next-token loss with `cross_entropy(ignore_index=IGNORE_INDEX)`, gradient accumulation, cosine schedule; `loss_fn=` / `batch_fn=` swap in another objective or batch layout; the final adapters are saved when no validation save happened |
| `finetune.data.load_tokenizer` | loads from the local snapshot and never runs code from the model repository |
| `finetune.dpo.train_dpo` | DPO on per-sequence log-probs from `cross_entropy_per_token`; reference log-probs precomputed once |
| `finetune.ppo.train_ppo` | PPO-clip with a value head on the trunk's hidden states |
| `CausalLM.gradient_checkpointing` | each block under `mx.checkpoint`: identical gradients; on a 12-layer toy model (hidden 256, B=2, T=512, LoRA r=8, M3 Pro) peak memory 981–1069 MB → 683–702 MB, step 76 → 96 ms |

Padding: `batch_iterator` pads label keys with `IGNORE_INDEX` (−100) and
every loss ignores it, so a sequence scores the same alone and in a padded
batch, and token id 0 is an ordinary token.

The trainers are covered by `tests/test_finetune.py` on a random-weight
2-layer model (no download). On a real checkpoint, `load_model` was
sanity-checked with `meta-llama/Llama-3.2-1B-Instruct` (bf16): loss 1.285
on a 22-token factual sentence and a correct greedy continuation. That
check is what exposed the RoPE bug fixed in 0.3.0 (see
[RoPE variants](#rope-variants)); with 0.2.0 no pretrained model loaded
through `CausalLM` computed correct attention.

## Looped transformers (`finetune.models.looped`)

A looped (weight-shared, recurrent-depth) LM runs one block of layers
several times: `embed → prelude → [loop block] × n_loops → coda → norm →
head`. Two ways to get one, and two kinds of adapter:

```bash
# a natively looped checkpoint (Ouro, arXiv 2510.25741): 24 layers x 4 loops
uv run python scripts/finetune_looped.py --model ByteDance/Ouro-1.4B \
    --dataset tatsu-lab/alpaca --max-samples 200 --adapter per-loop

# a standard LM turned into a looped one: layers 6..10 become one 2-layer
# block run twice, each loop with an SVD-initialised adapter
uv run python scripts/finetune_looped.py --model meta-llama/Llama-3.2-1B-Instruct \
    --loopify 6:10:2 --rank 64 --text-file samples.txt
```

| piece | what it does |
|---|---|
| `LoopedCausalLM` | prelude / shared loop block / coda; `model(ids, n_loops=k)` runs fewer loops with the same weights; `loop_states` returns the state after every loop |
| `lora.LoopLoRALinear`, `apply_loop_lora` | one LoRA adapter per loop on the same frozen weight: `y = W x + B_i A_i x` on loop `i`. `apply_lora` on the same block gives one adapter shared by all loops instead |
| `loopify(model, start, end, n_loops, rank)` | ties layers `[start, end)` of a standard `CausalLM` into a block of `(end − start) / n_loops` layers. The shared weight is the mean of the tied layers; each loop's adapter starts as the rank-`rank` SVD of what its original layer lost (Relaxed Recursive Transformers, arXiv 2410.20672), or at zero with `init="zero"`. Norm weights stay per loop. At full rank the conversion is exact |
| `load_ouro` | Ouro checkpoints: sandwich norms (`ModelConfig.sandwich_norm`), the output norm after every loop, the early-exit gate. `model(ids, exit="expected")` averages every loop's logits with the exit distribution, as Ouro's own training loss does |

Measured on an M3 Pro (18 GB, macOS 15.8.5, mlx 0.31.2, mains power),
bf16 weights, batch 2, sequences of at most 48 tokens, 28 steps on 28
short synthetic lines with 4 held out. These are checks that the
training path works on real weights, not quality results:

| run | trainable | held-out loss | step | peak Metal memory |
|---|---|---|---|---|
| Ouro-1.4B, per-loop LoRA r=8 (q, v, gate, up) | 18.1 M of 1453 M | 4.51 → 0.41 | 862 ms | 3.3 GB |
| Llama-3.2-1B, `--loopify 6:10:2`, r=64 on all 7 linears | 11.3 M of 1126 M | 4.90 → 0.92 | 192 ms | 2.5 GB |

- **Parity.** The Ouro port matches the upstream implementation
  (`transformers` 4.55.0, bf16, CPU) on a 20-token sentence: loss 1.1211
  against 1.1186, largest logit difference 0.27 on a scale of 25.8, same
  argmax at 19 of 20 positions. Both sides run in bf16 through 96 block
  applications; a float32 comparison was not run (5.7 GB per side). Loss
  by number of loops on that sentence: 2.47, 1.65, 1.18, 1.12.
- **Tying is not free.** `loopify` at full rank reproduces the original
  model; at low rank it does not. Tying 8 of Llama-3.2-1B's 16 layers
  into a 2-layer block (`4:12:4`) moves the loss on the sentence above
  from 1.29 to 5.6–6.9 for ranks 16–256 and for the mean-only init, so
  the looped model has to be trained (or distilled) back. Each large
  matrix costs one SVD: that conversion took 112 s.
- **Gradient checkpointing and loops.** `mx.checkpoint` re-runs a block
  during the backward pass, when the loop counter has already reached
  the last loop. The block wrapper pins the loop index it was called
  with; without that, every loop's gradient lands on the last loop's
  adapter (`tests/test_looped.py::test_gradient_checkpointing_same_gradients`).
- `merge_lora` refuses per-loop adapters: one shared weight cannot hold
  a different delta per loop.

## Speech: Qwen3-TTS (`finetune.models.qwen3_tts`)

LoRA fine-tuning of the talker of
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (January 2026), a
codec-token TTS language model: a 28-layer decoder reads text and predicts
the first codebook of each 12.5 Hz audio frame, and a 5-layer code
predictor fills in the other 15 codebooks from the decoder's hidden
state. Both use the generic block with QK-norm (`ModelConfig.qk_norm`).

```bash
# 1. audio -> codec tokens + speaker x-vector. This step needs the upstream
#    PyTorch package, in its own environment (it is not a dependency here)
uv venv /tmp/qwen-tts-env && uv pip install --python /tmp/qwen-tts-env/bin/python qwen-tts
/tmp/qwen-tts-env/bin/python scripts/prepare_qwen3_tts_data.py \
    --model <snapshot dir of Qwen/Qwen3-TTS-12Hz-0.6B-Base> --input raw.jsonl --output train.jsonl

# 2. LoRA on MLX, then merge and write an upstream-format checkpoint
uv run python scripts/finetune_tts.py --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
    --data train.jsonl --speaker-name my_voice --export outputs/my_voice

# 3. synthesis, again with the upstream package:
#    Qwen3TTSModel.from_pretrained("outputs/my_voice").generate_custom_voice(text=..., speaker="my_voice")
```

In scope: both transformers, embeddings and heads, the training layout,
the loss, strict checkpoint loading, and export. Not ported: the speech
tokenizer (audio ↔ codes) and the speaker encoder, hence steps 1 and 3.

Checked against the upstream package (`qwen-tts` 0.1.1, float32, CPU) on
4 utterances of real codec tokens, with the 0.6B Base checkpoint:

| quantity | MLX | upstream |
|---|---|---|
| first-codebook loss | 0.76021 | 0.76021 |
| code-predictor loss | 5.34985 | 5.34985 |
| largest talker logit difference (scale 43.8) | 7.5e-4 | |
| largest code-predictor logit difference (scale 31.6) | 2.0e-4 | |
| training rows before the first frame vs the prompt `generate()` builds (English and auto) | 2.1e-6 | |

The layout puts row *p* in charge of the codec token of row *p + 1*, and
feeds the code predictor the hidden state that predicted the frame's
first code. On the pretrained checkpoint that alignment gives the losses
above; the alternatives are at or above chance (ln 2048 = 7.62):

| alignment | first-codebook loss | code-predictor loss |
|---|---|---|
| as used here (the inference contract) | 0.76 | 5.35 |
| labels shifted one more step (what `talker(labels=...)` does to already-shifted labels) | 9.83 | |
| code predictor fed the frame's own row | | 7.63 |

The upstream fine-tuning script (`finetuning/sft_12hz.py`, read on
2026-12-22) passes pre-shifted labels to `talker(labels=...)`, takes the
code predictor's input from the frame's own row, and adds the text
embedding without `text_projection`; the last cannot run at 0.6B, where
the two widths differ (2048 and 1024). That script was read, not run
here, so the table shows what those choices cost on this checkpoint and
nothing about results people have obtained with it.

End to end (M3 Pro as above, bf16): 10 utterances of the macOS `say`
voice (29 s), 8 for training, LoRA r=16 on both transformers (7.0 M of
913 M parameters), 32 steps at 380 ms and 2.7 GB peak. Training loss
went from 2.3 to 0.31; the 2 held-out utterances did not improve (first
codebook 0.62 → 0.71), which is what 23 s of training audio should be
expected to do. The merged, exported checkpoint loaded in the upstream
package as a custom voice and synthesised an unseen sentence (3.1 s)
that Whisper base transcribed word for word. This shows the pipeline is
intact; it is not a claim about voice quality.

## Qwen4 building blocks: top-k and hashed n-gram embedding

Pieces of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(December 2026) as ops, each with a Metal kernel, and the text model
built from them ([below](#the-qwen4-text-model)). The released checkpoint
is 123 GB, of which the n-gram table alone is 160 M rows × 128 (41 GB in
bf16): it does not fit the 18 GB machine used here and was never run.

```python
from metalgrad.ops import topk, topk_router, NGramHash, ngram_ids, ngram_embedding

# MoE routing: 8 of 256 experts per token, renormalised
weights, experts = topk_router(router_logits, 8, norm=True)
# sparse-attention indexer: best key blocks per query, masked ones as -1
_, blocks = topk(scores, 512, mask_neg_inf=True)

spec = NGramHash.build(vocab_size=248320, ngram_size=3, heads_per_ngram=8,
                       vocab_size_base=10_000_000, eos_token_id=248044)   # seed 1234
rows = ngram_ids(input_ids, spec)                 # (B, T, 16) int32
emb = ngram_embedding(input_ids, table, spec)     # (B, T, 16 * dim)
```

- **`ngram_ids` / `ngram_embedding`.** Bigram and trigram hashes of the
  token ids (64-bit multiply and xor, one prime modulus per head), never
  crossing an `eos`, then a lookup of 16 rows per position. `NGramHash`
  derives the multipliers and primes the way the reference does.
- **`topk` / `topk_router`.** Selection along the last axis; values are
  gathered from the input, so gradients flow to the selected entries.
  The Metal kernel runs 32 threads per row and finds the k-th largest
  value in 8 counting passes whatever k is; among equal values it keeps
  the lowest index.
- **`ngram_compact_rows` / `ngram_embedding_delta` / `ngram_merge_delta`.**
  Train only the rows of the table that the data touches.

Checked against `transformers` 5.28.0.dev0 with the real Qwen4-35B-A3B
config and no weights: head sizes, offsets, multipliers and table length
identical; n-gram ids identical on 4 × 300 tokens with `eos` boundaries;
router indices identical and weights within 2.2e-5; the indexer's top-512
selects the same sets as `select_topk_indices`.

Against MLX ops (`scripts/bench_topk_ngram.py`; M3 Pro, 18 GB, macOS
15.8.5, mlx 0.31.2, mains power, desktop in use; variants interleaved,
min of 30, µs). "Floor" is an elementwise op on the same input, i.e.
what any GPU call costs at that size:

| top-k indices | Metal | `mx.argpartition` | floor | Metal is |
|---|---|---|---|---|
| 4 of 64, 8192 rows | 166 | 349 | 136 | 2.10× |
| router: 8 of 256, 4096 rows | 297 | 611 | 255 | 2.06× |
| 64 of 512, 4096 rows | 814 | 850 | 321 | 1.04× |
| 128 of 1024, 2048 rows | 747 | 947 | 306 | 1.27× |
| indexer: 512 of 2048, 2048 rows | 979 | 1457 | 428 | 1.49× |
| 2048 of 16384, 256 rows | 1783 | 3378 | 477 | 1.89× |
| sampling: 50 of 32000, 64 rows | 1538 | 2061 | 342 | 1.34× |

(Run of v0.6.0. The first two rows use the small-k kernel added in that
version; with the earlier kernel they were 0.80× and 0.99×.)

`topk(impl="auto")`, the default, uses a kernel from 512 entries per
row, and for k ≤ 8 on rows up to 1024; `mx.argpartition` for the rest
(short rows with a larger k).

| hashed n-gram embedding | Metal | MLX ops | Metal is |
|---|---|---|---|
| ids, 4 × 2048 tokens, 16 heads | 235 | 764 (int64 ops) | 3.3× |
| ids, 8 × 16384 tokens | 369 | 2267 | 6.2× |
| lookup forward, 3.2 M-row fp16 table | 799 (`gather`), 939 (`fused`) | 1031 | 1.3× |
| forward + backward, gradient on the whole table | 8627 | 8992 | 1.0× |
| forward + backward, row-sparse delta (128 k rows touched) | 2009 | | 4.3× over the dense gradient |

What was changed after the first version, component by component:

| component | where the time went | change | effect |
|---|---|---|---|
| top-k kernel | one thread per row scanning the row serially: latency grew with the row length (1.7 ms for 8 rows of 2048) | 32 threads per row over contiguous chunks, counts combined with SIMD-group sums, 4 bits per pass | 512 of 2048: 2440 → 880 µs; from slower than MLX to 1.5× faster |
| top-k, MLX path | a negated copy of the input before `argpartition` | partition ascending and take the tail | one pass over the input saved |
| n-gram hash | the 64-bit `%` (emulated on the GPU), once per head | mix once per n-gram order; fold the modulus in 32-bit steps when the primes are below 2²⁴ (Qwen4's are 10⁷) | 8 × 16384 tokens: 1058 → 308 µs in the same run; 6.2× over MLX instead of 2× |
| lookup | already memory-bound (33 MB moved in 0.8 ms) | none; the fused hash + copy kernel is kept but is not faster than hash + MLX indexing | |
| backward to the table | allocating and zero-filling a gradient the size of the table (8.2 ms of 8.6 ms; 41 GB at Qwen4's size) | train a `delta` over the touched rows, merge once at the end | 4.3× here, and independent of the table size |
| measurement | min of 8, variant by variant, moved 2× between runs at these sub-millisecond sizes | interleaved variants, min of 30, floor reported | the first version's "top-k is 0.4–0.7×" was partly this noise |

### MoE expert dispatch and decoding in steps

```python
from metalgrad.ops import moe_dispatch
weights, experts = topk_router(x @ router_weight.T, 8, norm=True)
y = moe_dispatch(x, experts, weights, gate_up, down)     # (tokens, hidden)

rows = ngram_ids(new_tokens, spec, context=previous_two_tokens)   # generation
```

- **`moe_dispatch`** runs each token through its routed experts only.
  The (token, expert) pairs are bucketed by expert into one padded
  (experts, capacity, hidden) batch and go through two batched matmuls,
  instead of one pair of matmuls per expert. The padding is the routing
  imbalance: 1.62× the needed rows for 512 tokens under random routing.
  `impl="dense"` (every expert on every token) is the reference.
- Router + dispatch + shared expert reproduce `transformers`'
  `Qwen4MoeTextSparseMoeBlock` on a 32-expert configuration: largest
  difference 7.6e-6 on a scale of 27.
- **`context=`** on `ngram_ids` / `ngram_embedding` gives the ids of a
  continuation as if the whole sequence had been hashed, which is what
  the reference keeps a token cache for.

`scripts/bench_moe.py` (same machine; 256 experts, 8 per token, fp16,
512 tokens, at half of Qwen4's width: hidden 1024, expert width 256;
interleaved, min of 10, ms):

| | bucketed | loop over experts | |
|---|---|---|---|
| forward | 5.8 | 29.6 | 5.1× |
| forward + gradient to the input | 11.0 | 55.8 | 5.1× |

At Qwen4's real width (`--hidden 2048`: hidden 2048, expert width 512,
1.6 GB of expert weights; 77 % of memory free at the start):

| | bucketed | loop over experts | |
|---|---|---|---|
| forward | 20.8 | 82.4 | 4.0× |
| forward + gradient to the input | 37.1 | 129.3 | 3.5× |

The script refuses to start below 15 % free memory (a first attempt at
this size, started at 7 %, hung and had to be stopped).

### Router, sparse-attention indexer, packed sequences

```python
from metalgrad.ops import (
    compression_counts, compression_groups, indexer_scores, indexer_select, indexer_mask,
)
counts = compression_counts(padding_mask)                      # (B, L + 1) valid-token counts
groups, tail = compression_groups(keys, counts, 4)             # (B, G, 4, D), unfinished group
k = pooled_and_normalised(groups)                              # the model's own layers
idx = indexer_select(q, k, counts, budget=2048, group_size=4)  # (B, Q, 2051) positions, -1 = none
mask = indexer_mask(indexer_scores(q, k), counts, 2048, 4)     # (B, Q, L) bool, same selection
out = mx.fast.scaled_dot_product_attention(Q, K, V, scale=s, mask=mask[:, None])

rows = ngram_ids(packed_ids, spec, seq_idx=seq_idx)            # several sequences in one row
```

- **Indexer.** Each query attends to a budget of past tokens. Keys are
  pooled in groups of 4 valid tokens, the query scores the groups that
  are complete before it, keeps the best 512, and adds its own
  unfinished group. `compression_groups` lays the tokens out (padding
  skipped, continuation with a `tail` for decoding in steps,
  differentiable); the selection is one Metal kernel, 32 threads per
  query, that masks, runs the top-k threshold search and writes token
  positions (`select_compression_indices` / `indexer_select`) or the
  attention mask row itself (`indexer_mask`). Packed rows
  (`packed_compression_counts`) keep sequences apart.
- **Router.** k ≤ 8 on rows up to 1024 has its own kernel: every lane
  keeps a sorted list of its chunk's best k, then k rounds merge the
  lanes. The result is sorted, so `topk_router` is that kernel, one
  gather and a softmax over the selected logits.
- **`seq_idx=`** on `ngram_ids` / `ngram_embedding`: n-grams stop at a
  change of sequence id as they do at an `eos`.

Checked against `transformers` 5.28.0.dev0: `prepare_compression_groups`
(groups and tails identical, also in two steps), `select_compression_indices`
(same selected sets and identical tails on plain, padded, over-budget,
packed and cached inputs; the kernel does not return groups in score
order), `build_selection_mask`, `create_compression_mask` (padded and
packed), the `Qwen4MoeTextQSAIndexer` module with random weights and the
model's rotary embedding (same sets for every query), and the n-gram
layer with `seq_idx` (ids identical).

`scripts/bench_indexer.py` (same machine and method, µs):

| | Metal | MLX ops | floor | Metal is |
|---|---|---|---|---|
| sorted top-8 of 256, 512 rows | 140 | 248 | 129 | 1.8× |
| sorted top-8 of 256, 4096 rows | 259 | 643 | 259 | 2.5× |
| whole router (weights + indices), 4096 rows | 376 | 795 | | 2.1× |
| indexer scores, 4096 queries × 1024 groups | 1609 | 3756 | | 2.3× |
| indexer scores, 8192 queries × 2048 groups | 5225 | 13146 | | 2.5× |
| indexer indices, 4096 queries × 1024 groups, budget 2048 | 1480 | 7593 | 480 | 5.1× |
| indexer mask, same | 1554 | 11796 (indices, then scatter) | 480 | 7.6× |
| indexer indices, 8192 queries × 2048 groups | 3976 | 18829 | 1492 | 4.7× |
| indexer mask, same | 5127 | 31185 | 1492 | 6.1× |
| n-gram ids, 8 × 16384 tokens, with `seq_idx` | 806 | | | 1.02× the time without (792) |

In the indexer the top-k itself was never the cost (1.0–1.5 ms): the
MLX-op version spends its time in the dozen array operations around it
(masking, sorting 512 groups per query, expanding to 2051 positions,
mapping ranks to positions, scattering into the mask), which the kernel
does per query in registers. Scoring was next: the matmul itself is a
third of it, the rest is writing the per-head products (268 MB at 8192
queries) and reading them back to sum them. `indexer_scores` keeps them
in registers (since v0.7; its result is a constant for the gradient,
`impl="mx"` is the differentiable form).

There is no kernel for the MoE dispatch: 80 % of its time (5.1 of 6.3 ms)
is the two MLX matmuls.

### Gated delta rule (linear attention)

```python
from metalgrad.ops import gated_delta
out, state = gated_delta(q, k, v, decay, beta, state=None)   # (B, T, heads, dim) in and out
```

The recurrence of Gated DeltaNet, three layers in four of Qwen4 (also
Qwen3-Next and Qwen3.5). A (K, V) state per head is updated token by
token. The usual fast form solves a triangular system per 64-token chunk,
which MLX does on the CPU only. The value columns of the state are
independent, so here each is one GPU thread that walks through time with
its K numbers in registers. The backward is the adjoint recurrence as a
second kernel; it stores the state every 16 steps and recomputes between.

`scripts/bench_gated_delta.py`, one Qwen4 layer (16 key heads, 32 value
heads, 128 × 128 state), batch 1, ms, interleaved, min of 6, against the
chunked form in MLX ops:

| | kernel | chunked | |
|---|---|---|---|
| forward, 512 tokens | 4.9 | 15.7 | 3.2× |
| forward + gradients, 512 tokens | 43.3 | 69.8 | 1.6× |
| forward, 2048 tokens | 18.5 | 32.3 | 1.7× |
| forward + gradients, 2048 tokens | 167.6 | 352.0 | 2.1× |
| peak memory with gradients, 2048 tokens | 0.9 GB | 2.7 GB | |

### The Qwen4 text model

```python
from metalgrad.finetune.models import Qwen4MoeConfig, Qwen4MoeCausalLM, load_qwen4_moe

model = load_qwen4_moe("path/to/checkpoint")      # config.json + *.safetensors
logits = model(input_ids)                         # padding_mask=, position_ids= optional
cache = model.make_cache()                        # decoding in steps, unpadded batch
logits = model(prompt, cache=cache); logits = model(next_token, cache=cache)
```

`finetune/models/qwen4_moe.py`: hyper-connections, Gated DeltaNet,
attention over the indexer's selection, sparse MoE and the hashed n-gram
layer. It takes `apply_lora` and `train_sft` like the other models
(`target_modules` e.g. `q_proj`, `v_proj`, `in_proj_qkv`, `out_proj`).

Checked against `transformers` 5.28.0.dev0 `Qwen4MoeForCausalLM` with a
5-layer random-weight configuration (float32):

| | largest difference | scale |
|---|---|---|
| logits, 2 × 90 tokens | 2.5e-6 | 2.3 |
| logits, left-padded batch | 2.5e-6 | 2.4 |
| logits, 3-axis (image-style) positions | 3.1e-6 | 2.5 |
| logits, 41-token prompt then 19 single steps | 2.3e-6 | 2.3 |
| gradients, all 139 parameters | 1.0e-3 relative | |

The loss is identical (5.862207). Both checkpoint layouts load (merged
experts, one tensor per expert). From the released checkpoint only the
tensor headers were read: all of its text tensors map onto the model with
the right shapes (55.5 B parameters, n-gram table included).

Where two groups have exactly the same indexer score, the lower index
wins. That is upstream's `deterministic` rule, used for the comparison;
its default leaves ties to `torch.topk`, and with 4 small index heads a
tie at score 0 did occur in the test.

Not covered: the vision tower, the multi-token-prediction head, the
router's auxiliary loss (off by default upstream), decoding with a padded
batch, gradient checkpointing (`train_sft` ignores the option for this
model). Generation regroups the indexer's keys at every step. The model
has not been run with released weights. In bf16 the logits move by 0.011
on average from the float32 ones (upstream's own bf16: 0.011), with
outliers of 0.8 (upstream 0.5) where rounding flips an expert or group.

## Higher-level convenience APIs

- **`swiglu_ffn(x, W_gate_up, W_down, ...)`** — Llama-style SwiGLU FFN
  block with the standard fused gate+up matmul (W_gate and W_up
  stacked along the output axis). Use `stack_gate_up(W_gate, W_up)`
  once at model init. The fusion saves one matmul dispatch but speed
  is neutral at training-scale shapes (matmul compute dominates), so
  this is shipped as ergonomic API, not as a speedup.

- **`attention`** — re-export of `mx.fast.scaled_dot_product_attention`.

## RoPE variants

The rotation kernel is the same across every "variant" in the
literature — only the per-dimension angular frequencies differ.
`mx.fast.rope` already accepts a `freqs` argument; this module supplies
the frequency-table builders and matched wrappers for each variant
seen in modern LLMs.

| variant | wrapper | what it does |
|---|---|---|
| vanilla (Su 2021) | `rope_standard` | `θ_i = base^(−2i/d)`, no scaling |
| Position Interpolation (Chen 2023) | `rope_linear_pi` | scales positions: `θ → θ / scale` |
| NTK-aware (bloc97 2023) | `rope_ntk_aware` | scales the base: `base' = base · scale^(d/(d−2))` |
| YaRN (Peng 2023) | `rope_yarn` | smooth piecewise interpolation between PI and standard, ramp based on rotation count |
| Llama 3.1 (Meta 2024) | `rope_llama3` | piecewise scaling with `(low_freq_factor, high_freq_factor, original_max_pos)` |

The builders return angular frequencies θ_i (angle = position · θ_i).
`mx.fast.rope(freqs=...)` takes the reciprocal, 1/θ_i, so pass
`freqs=1.0 / rope_freqs_yarn(...)` when calling it directly; the wrappers
do this for you.

> **Fixed in 0.3.0.** Up to 0.2.0 the wrappers passed θ_i itself, which
> rotates by position / θ_i. Outputs were finite and the only RoPE test
> checked finiteness, so it went unnoticed until a real checkpoint was
> loaded: Ouro-1.4B scored 6.90 on a sentence where the fixed code scores
> 1.12. `tests/test_rope.py` now compares every variant with the rotation
> written out in NumPy. The frequency table is float32 whatever the
> activation dtype. `rope_yarn` follows the paper's ramp (linear in the
> rotation count), which is not the ramp `transformers` uses (linear in
> the dimension index), and it does not apply YaRN's attention temperature.

## Testing

Two checkers ship in `metalgrad.testing`:

```python
from metalgrad.testing import gradcheck, vjp_check

# finite differences against autograd
gradcheck(lambda x, w: mx.sum(my_op(x, w) ** 2), [x, w], rtol=5e-2)

# outputs and gradients against an mx-only reference, under a random
# cotangent; exact to FP32 rounding, and usable in FP16 / BF16 where a
# finite difference is noise
vjp_check(my_op, my_op_mx, [x, w], rtol=1e-5)
```

`uv run pytest` runs 169 tests in a few seconds:

| file | covers |
|---|---|
| `tests/test_gradcheck.py` | every op: finite differences and VJP against an mx reference |
| `tests/test_cross_entropy_options.py` | `ignore_index`, label smoothing, reductions, N-D inputs, out-of-range labels, FP16 / BF16 |
| `tests/test_differentiable_reference.py` | `differentiable(reference=...)`, `vjp_check` (including that it rejects a VJP that is 0.1 % off), every norm path and shape class, half precision |
| `tests/test_finetune.py` | LoRA / QLoRA, padding, SFT, DPO, PPO, gradient checkpointing, weight loader, on a random 2-layer model |
| `tests/test_rope.py` | every RoPE variant against a NumPy rotation, offsets, half precision |
| `tests/test_topk_ngram.py` | both top-k implementations and the n-gram hash against NumPy, `eos` boundaries, gradients, the Qwen4-35B constants |
| `tests/test_moe.py` | bucketed MoE dispatch against the dense reference (values, all four gradients, skewed routing), n-gram hashing in steps |
| `tests/test_looped.py` | `loopify` (exact at full rank, against an unrolled reference), per-loop adapters, checkpointing, Ouro-style exit gate and loader, quantized base, training |
| `tests/test_tts.py` | Qwen3-TTS layout and label alignment, causality of both transformers, checkpoint round trip, LoRA training, merge and export |

## Scope

See [`docs/scope.md`](docs/scope.md) for the full statement.

- **In:** the `@differentiable` wrapper + a curated set of common
  training ops + gradient testing infrastructure, and `metalgrad.finetune`
  as the worked application of those ops. MLX backend, Apple Silicon only.
- **Out:** CUDA, a general optimizer / dataloader framework, higher-order
  gradients, forward-mode AD, inference-only paths, source sharing with
  sister repos.

## Install

```bash
git clone git@github.com:feiyuehchen/MetalGrad.git
cd MetalGrad
uv sync                 # mlx + numpy, and pytest in the dev group
uv run pytest           # 82 tests, about 2 s
```

Runtime dependencies are `mlx` and `numpy` only. `uv sync --extra finetune`
adds `transformers`, `datasets` and `huggingface-hub` for the
`scripts/finetune_*.py` command lines.

## Relationship to other repos

- [`conv1d_for_apple_silicon`](https://github.com/feiyuehchen/conv1d_for_apple_silicon)
  — sister project, inference-only Conv1d dispatcher.
  Source-independent from MetalGrad. If `conv1d_for_apple_silicon`'s
  training path benefits from our training-safe ops in the future, it
  can import them; MetalGrad itself takes no dependency on the conv1d
  repo.

## License

MIT, see [`LICENSE`](LICENSE).

