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
from metalgrad.ops.matmul import matmul
from metalgrad.ops.rms_norm import rms_norm
from metalgrad.ops.conv1d import conv1d
from metalgrad.ops.conv2d import conv2d
from metalgrad.ops.depthwise_conv2d import depthwise_conv2d
from metalgrad.ops.layer_norm import layer_norm
from metalgrad.ops.attention import attention
from metalgrad.ops.activations import swiglu, geglu, squared_relu, log_sigmoid
from metalgrad.ops.swiglu_ffn import swiglu_ffn, swiglu_ffn_unfused, stack_gate_up
from metalgrad.ops.cross_entropy import cross_entropy, cross_entropy_per_token
from metalgrad.ops.mse import mse
from metalgrad.ops.kl_div import kl_div_logits
from metalgrad.ops.rope import (
    rope_freqs_standard, rope_freqs_linear_pi, rope_freqs_ntk_aware,
    rope_freqs_yarn, rope_freqs_llama3,
    rope_standard, rope_linear_pi, rope_ntk_aware, rope_yarn, rope_llama3,
)
from metalgrad.ops.adaln import adaln
from metalgrad.ops.topk import topk, topk_router
from metalgrad.ops.moe import moe_dispatch
from metalgrad.ops.indexer import (
    compression_counts, packed_compression_counts, compression_groups,
    indexer_scores, select_compression_indices, indexer_select, indexer_mask,
    selection_mask,
)
from metalgrad.ops.ngram_embedding import (
    NGramHash, ngram_ids, ngram_embedding,
    ngram_compact_rows, ngram_embedding_delta, ngram_merge_delta,
)
from metalgrad.ops.optim import adamw_step, ema_update, clip_grad_norm
from metalgrad.ops.group_norm import group_norm
from metalgrad.ops.losses_extra import (
    l1_loss, smooth_l1_loss, cosine_loss, l2_normalize,
)
from metalgrad.ops.position import sinusoidal_pe

__all__ = [
    "compression_counts", "packed_compression_counts", "compression_groups",
    "indexer_scores", "select_compression_indices", "indexer_select", "indexer_mask",
    "selection_mask",
    "topk", "topk_router", "moe_dispatch", "NGramHash", "ngram_ids", "ngram_embedding",
    "ngram_compact_rows", "ngram_embedding_delta", "ngram_merge_delta",
    "matmul", "rms_norm",
    "conv1d", "conv2d", "depthwise_conv2d",
    "layer_norm",
    "attention",
    "swiglu", "geglu", "squared_relu", "log_sigmoid",
    "swiglu_ffn", "swiglu_ffn_unfused", "stack_gate_up",
    "cross_entropy", "cross_entropy_per_token", "mse", "kl_div_logits",
    "rope_freqs_standard", "rope_freqs_linear_pi", "rope_freqs_ntk_aware",
    "rope_freqs_yarn", "rope_freqs_llama3",
    "rope_standard", "rope_linear_pi", "rope_ntk_aware",
    "rope_yarn", "rope_llama3",
    "adaln",
    "adamw_step", "ema_update", "clip_grad_norm",
    "group_norm",
    "l1_loss", "smooth_l1_loss", "cosine_loss", "l2_normalize",
    "sinusoidal_pe",
]
