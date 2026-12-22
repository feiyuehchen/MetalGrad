"""Pre-built ops for training on Apple Silicon.

Three kinds, chosen per op by measurement (`scripts/bench_vs_mlx_fast.py`):

  * Metal-kernel forward + explicit VJP where that beats the best MLX
    formulation: `cross_entropy`, `cross_entropy_per_token`,
    `kl_div_logits`, `group_norm`, `adaln`.
  * `mx.compile`-fused forward (+ closed-form VJP): the GLU activations
    and the small losses.
  * Thin re-exports where MLX is already at the hardware limit:
    `rms_norm`, `layer_norm` (`mx.fast.*`; `impl="metal"` selects the
    kernel version), `matmul`, the convs, `attention`, RoPE.

Import like:

    from metalgrad.ops import cross_entropy, rms_norm
"""
from metalgrad.ops.activations import geglu, log_sigmoid, squared_relu, swiglu
from metalgrad.ops.adaln import adaln
from metalgrad.ops.attention import attention
from metalgrad.ops.conv1d import conv1d
from metalgrad.ops.conv2d import conv2d
from metalgrad.ops.cross_entropy import cross_entropy, cross_entropy_per_token
from metalgrad.ops.depthwise_conv2d import depthwise_conv2d
from metalgrad.ops.gated_delta import gated_delta
from metalgrad.ops.group_norm import group_norm
from metalgrad.ops.indexer import (
    compression_counts,
    compression_groups,
    indexer_mask,
    indexer_scores,
    indexer_select,
    packed_compression_counts,
    select_compression_indices,
    selection_mask,
)
from metalgrad.ops.kl_div import kl_div_logits
from metalgrad.ops.layer_norm import layer_norm
from metalgrad.ops.losses_extra import (
    cosine_loss,
    l1_loss,
    l2_normalize,
    smooth_l1_loss,
)
from metalgrad.ops.matmul import matmul
from metalgrad.ops.moe import moe_dispatch
from metalgrad.ops.mse import mse
from metalgrad.ops.ngram_embedding import (
    NGramHash,
    ngram_compact_rows,
    ngram_embedding,
    ngram_embedding_delta,
    ngram_ids,
    ngram_merge_delta,
)
from metalgrad.ops.optim import adamw_step, clip_grad_norm, ema_update
from metalgrad.ops.position import sinusoidal_pe
from metalgrad.ops.rms_norm import rms_norm
from metalgrad.ops.rope import (
    rope_freqs_linear_pi,
    rope_freqs_llama3,
    rope_freqs_ntk_aware,
    rope_freqs_standard,
    rope_freqs_yarn,
    rope_linear_pi,
    rope_llama3,
    rope_ntk_aware,
    rope_standard,
    rope_yarn,
)
from metalgrad.ops.swiglu_ffn import stack_gate_up, swiglu_ffn, swiglu_ffn_unfused
from metalgrad.ops.topk import topk, topk_router

__all__ = [
    "NGramHash",
    "adaln",
    "adamw_step",
    "attention",
    "clip_grad_norm",
    "compression_counts",
    "compression_groups",
    "conv1d",
    "conv2d",
    "cosine_loss",
    "cross_entropy",
    "cross_entropy_per_token",
    "depthwise_conv2d",
    "ema_update",
    "gated_delta",
    "geglu",
    "group_norm",
    "indexer_mask",
    "indexer_scores",
    "indexer_select",
    "kl_div_logits",
    "l1_loss",
    "l2_normalize",
    "layer_norm",
    "log_sigmoid",
    "matmul",
    "moe_dispatch",
    "mse",
    "ngram_compact_rows",
    "ngram_embedding",
    "ngram_embedding_delta",
    "ngram_ids",
    "ngram_merge_delta",
    "packed_compression_counts",
    "rms_norm",
    "rope_freqs_linear_pi",
    "rope_freqs_llama3",
    "rope_freqs_ntk_aware",
    "rope_freqs_standard",
    "rope_freqs_yarn",
    "rope_linear_pi",
    "rope_llama3",
    "rope_ntk_aware",
    "rope_standard",
    "rope_yarn",
    "select_compression_indices",
    "selection_mask",
    "sinusoidal_pe",
    "smooth_l1_loss",
    "squared_relu",
    "stack_gate_up",
    "swiglu",
    "swiglu_ffn",
    "swiglu_ffn_unfused",
    "topk",
    "topk_router",
]
