"""Generic decoder-only transformer using metalgrad ops.

Works for Llama, Qwen2, DeepSeek-Coder, and any model that follows
the standard (GQA + RoPE + SwiGLU + RMSNorm) architecture.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from metalgrad.ops import rms_norm, attention, swiglu, rope_standard, rope_llama3
from .config import ModelConfig


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)

        self._rope_fn = self._make_rope_fn(cfg)

    @staticmethod
    def _make_rope_fn(cfg: ModelConfig):
        dims = cfg.head_dim
        if cfg.rope_scaling and cfg.rope_scaling.get("rope_type") == "llama3":
            s = cfg.rope_scaling
            return lambda x, offset: rope_llama3(
                x, dims,
                original_max_pos=s["original_max_position_embeddings"],
                factor=s["factor"],
                low_freq_factor=s.get("low_freq_factor", 1.0),
                high_freq_factor=s.get("high_freq_factor", 4.0),
                base=cfg.rope_theta,
                offset=offset,
            )
        return lambda x, offset: rope_standard(
            x, dims, base=cfg.rope_theta, offset=offset,
        )

    def __call__(self, x: mx.array, mask: mx.array | None = None, offset: int = 0):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self._rope_fn(q, offset)
        k = self._rope_fn(k, offset)

        if self.n_kv_heads < self.n_heads:
            reps = self.n_heads // self.n_kv_heads
            k = mx.repeat(k, reps, axis=1)
            v = mx.repeat(v, reps, axis=1)

        out = attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm_weight = mx.ones(cfg.hidden_size)
        self.post_attention_layernorm_weight = mx.ones(cfg.hidden_size)
        self._eps = cfg.rms_norm_eps

    def __call__(self, x: mx.array, mask: mx.array | None = None, offset: int = 0):
        h = x + self.self_attn(
            rms_norm(x, self.input_layernorm_weight, self._eps), mask, offset)
        out = h + self.mlp(
            rms_norm(h, self.post_attention_layernorm_weight, self._eps))
        return out


def _checkpointed_block(layer: TransformerBlock, h: mx.array,
                        mask: mx.array | None, offset: int) -> mx.array:
    """Run one block under `mx.checkpoint`.

    The trainable parameters go in as an explicit argument so their
    gradients flow through the checkpoint boundary (a closed-over
    parameter would be a constant to it)."""
    if mask is None:
        def inner(params, h):
            layer.update(params)
            return layer(h, None, offset)
        return mx.checkpoint(inner)(layer.trainable_parameters(), h)

    def inner(params, h, mask):
        layer.update(params)
        return layer(h, mask, offset)
    return mx.checkpoint(inner)(layer.trainable_parameters(), h, mask)


class CausalLM(nn.Module):
    """Decoder-only LM with metalgrad-accelerated ops."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm_weight = mx.ones(cfg.hidden_size)
        self._eps = cfg.rms_norm_eps
        # When True, each block runs under mx.checkpoint: the backward
        # recomputes the block's activations from its input instead of
        # keeping them, trading one extra block forward for memory.
        self.gradient_checkpointing = False

        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

    def hidden_states(
        self,
        input_ids: mx.array,
        mask: mx.array | None = None,
        offset: int = 0,
    ) -> mx.array:
        """Run the transformer trunk and return the final hidden states
        (after the output norm, before lm_head). (B, T, hidden_size)."""
        h = self.embed_tokens(input_ids)

        if mask is None and input_ids.shape[1] > 1:
            T = input_ids.shape[1]
            mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
            mask = mask.astype(h.dtype)

        for layer in self.layers:
            if self.gradient_checkpointing:
                h = _checkpointed_block(layer, h, mask, offset)
            else:
                h = layer(h, mask, offset)

        return rms_norm(h, self.norm_weight, self._eps)

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        """Project final hidden states to vocab logits (B, T, V)."""
        if self.lm_head is not None:
            return self.lm_head(h)
        return h @ self.embed_tokens.weight.T

    def __call__(
        self,
        input_ids: mx.array,
        mask: mx.array | None = None,
        offset: int = 0,
    ) -> mx.array:
        """Forward pass. Returns logits (B, T, V)."""
        return self.logits_from_hidden(self.hidden_states(input_ids, mask, offset))

    @property
    def num_params(self) -> int:
        import mlx.utils
        return sum(p.size for _, p in mlx.utils.tree_flatten(self.parameters()))
