"""Qwen4-MoE text model (`qwen4_moe`, e.g. Qwen4-35B-A3B) on metalgrad ops.

Every layer is ``mixer -> sparse MoE``, each behind a gated residual over
``hc_count`` parallel streams (hyper-connections). Three layers in four
mix with Gated DeltaNet (`ops.gated_delta`), the fourth with attention
over the tokens an indexer selects (`ops.indexer`); the layers in
``ple_layer_ids`` first add hashed n-gram features (`ops.ngram_embedding`).

Text only: no vision tower, no multi-token-prediction head, no router
auxiliary loss (off by default upstream). Module names are those of the
checkpoint, so `load_weights_dict` is a rename-free copy apart from the
sharded n-gram table and the convolution kernels.

    model = Qwen4MoeCausalLM(Qwen4MoeConfig.from_hf(json_dict))
    logits = model(input_ids)                          # (B, T, vocab)
    logits = model(input_ids, padding_mask=mask)       # 1 = token, 0 = padding
    cache = model.make_cache(); model(prompt, cache=cache); model(next_token, cache=cache)

Of groups with exactly the same indexer score the one with the lower
index wins (upstream's ``deterministic`` rule; its default leaves ties to
`torch.topk`). The indexer's choice of tokens is not differentiable, so its weights get
no gradient from the loss (as upstream).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_unflatten

from metalgrad.finetune.models.looped import check_coverage
from metalgrad.ops.gated_delta import gated_delta
from metalgrad.ops.indexer import (
    compression_counts,
    compression_groups,
    indexer_mask,
    indexer_scores,
)
from metalgrad.ops.moe import moe_dispatch
from metalgrad.ops.ngram_embedding import NGramHash, ngram_embedding
from metalgrad.ops.topk import topk_router


@dataclass
class Qwen4MoeConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    layer_types: list = field(default_factory=list)     # default: every 4th layer is attention
    rms_norm_eps: float = 1e-6
    # attention and its indexer
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: tuple = (11, 11, 10)
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # gated delta net
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    # mixture of experts
    num_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    # hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 256
    # hashed n-gram features; layer ids count from 1
    ple_layer_ids: list = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    seed: int = 1234
    eos_token_id: int = 248044

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                                for i in range(self.num_hidden_layers)]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types needs one entry per layer")
        if self.indexer_kv_heads != 1:
            raise ValueError("only one indexer key head is supported")
        if self.output_gate_type not in ("sigmoid", "silu"):
            raise ValueError(f"output_gate_type {self.output_gate_type!r} is not supported")

    @classmethod
    def from_hf(cls, cfg: dict) -> Qwen4MoeConfig:
        """From a checkpoint's ``config.json`` (the whole file or its ``text_config``)."""
        t = cfg.get("text_config", cfg)
        if t.get("hidden_act", "silu") != "silu":
            raise ValueError(f"hidden_act {t['hidden_act']!r} is not supported")
        rope = t.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"rope_type {rope['rope_type']!r} is not supported")
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in t.items() if k in known and v is not None}
        kw |= {k: rope[k] for k in ("rope_theta", "partial_rotary_factor", "mrope_section") if k in rope}
        if t.get("ple_layer_ids") is None:
            kw["ple_layer_ids"] = []
        if isinstance(kw.get("eos_token_id"), list):
            kw["eos_token_id"] = kw["eos_token_id"][0]
        return cls(**kw)


# ── small pieces ─────────────────────────────────────────────────────────────

class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm with gain ``1 + weight``; over groups of ``group`` features
    when the input concatenates several streams."""

    def __init__(self, dims: int, eps: float, group: int | None = None):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps
        self.group = group or dims

    def __call__(self, x):
        y = mx.fast.rms_norm(x.reshape(*x.shape[:-1], -1, self.group), None, self.eps)
        return y.reshape(x.shape) * (1.0 + self.weight).astype(x.dtype)


class CausalDepthwiseConv(nn.Module):
    """Causal depthwise convolution followed by SiLU; ``weight`` (channels,
    kernel). Written as a sum over the few taps, which MLX fuses."""

    def __init__(self, channels: int, kernel: int, dilation: int = 1):
        super().__init__()
        self.weight = mx.zeros((channels, kernel))
        self.dilation = dilation

    def __call__(self, x, past=None):
        """x (B, T, C); ``past`` the last ``(kernel - 1) * dilation`` inputs.
        Returns the output and the next ``past``."""
        kernel = self.weight.shape[1]
        reach = (kernel - 1) * self.dilation
        b, t, c = x.shape
        if past is None:
            past = mx.zeros((b, reach, c), dtype=x.dtype)
        full = mx.concatenate([past, x], axis=1)
        y = sum(full[:, j * self.dilation:j * self.dilation + t] * self.weight[:, j]
                for j in range(kernel))
        return nn.silu(y), full[:, full.shape[1] - reach:]


def _apply_rope(x, cos, sin):
    """Rotate the first ``cos.shape[-1]`` features (halves paired)."""
    r = cos.shape[-1]
    a, rest = x[..., :r], x[..., r:]
    turned = mx.concatenate([-a[..., r // 2:], a[..., :r // 2]], axis=-1)
    return mx.concatenate([a * cos + turned * sin, rest], axis=-1)


def _mask_tokens(x, padding_mask):
    return x if padding_mask is None else x * padding_mask[..., None].astype(x.dtype)


# ── layers ───────────────────────────────────────────────────────────────────

class GatedResidual(nn.Module):
    """Read one hidden state out of ``hc_count`` streams, and the weights
    that write a block's output back into each of them."""

    def __init__(self, cfg: Qwen4MoeConfig, inject: bool = True):
        super().__init__()
        self.n, self.h = cfg.hc_count, cfg.hidden_size
        wide = self.n * self.h
        self.hc_norm = ZeroCenteredRMSNorm(wide, cfg.rms_norm_eps, group=self.h)
        self.input_mix_weight_down = nn.Linear(wide, cfg.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, wide, bias=False)
        if inject:
            self.block_inject_weight = nn.Linear(wide, self.n, bias=False)

    def read(self, streams):
        """(mixed input (B, T, H), normalised streams)."""
        normed = self.hc_norm(streams)
        gate = mx.sigmoid(self.input_mix_weight_up(nn.silu(self.input_mix_weight_down(normed) / self.n)))
        mixed = (gate * normed).reshape(*streams.shape[:-1], self.n, self.h).mean(axis=-2)
        return mixed, normed

    def write(self, streams, normed, out):
        w = 2 * mx.sigmoid(self.block_inject_weight(normed) / self.n)
        return streams + (out[..., None, :] * w[..., None]).reshape(streams.shape)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig):
        super().__init__()
        self.hk, self.hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.kd, self.vd = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.gate_act = mx.sigmoid if cfg.output_gate_type == "sigmoid" else nn.silu
        self.eps = cfg.rms_norm_eps
        h, kdim, vdim = cfg.hidden_size, self.hk * self.kd, self.hv * self.vd
        self.in_proj_qkv = nn.Linear(h, 2 * kdim + vdim, bias=False)
        self.in_proj_z = nn.Linear(h, vdim, bias=False)
        self.in_proj_b = nn.Linear(h, self.hv, bias=False)
        self.in_proj_a = nn.Linear(h, self.hv, bias=False)
        self.conv1d = CausalDepthwiseConv(2 * kdim + vdim, cfg.linear_conv_kernel_dim)
        self.dt_bias = mx.ones((self.hv,))
        self.A_log = mx.log(mx.random.uniform(0.01, 16, (self.hv,)))
        self.norm = nn.RMSNorm(self.vd, eps=self.eps)
        self.out_proj = nn.Linear(vdim, h, bias=False)

    def __call__(self, x, padding_mask=None, cache=None):
        x = _mask_tokens(x, padding_mask)
        b, t, _ = x.shape
        cache = {} if cache is None else cache
        mixed, cache["conv"] = self.conv1d(self.in_proj_qkv(x), cache.get("conv"))
        kdim = self.hk * self.kd
        f = mx.float32
        q = mixed[..., :kdim].reshape(b, t, self.hk, self.kd).astype(f)
        k = mixed[..., kdim:2 * kdim].reshape(b, t, self.hk, self.kd).astype(f)
        v = mixed[..., 2 * kdim:].reshape(b, t, self.hv, self.vd)
        q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * self.kd ** -0.5
        k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        beta = mx.sigmoid(self.in_proj_b(x))
        rate = mx.exp(self.A_log.astype(f)) * nn.softplus(self.in_proj_a(x).astype(f) + self.dt_bias)
        out, cache["state"] = gated_delta(q, k, v, mx.exp(-rate), beta, cache.get("state"))
        gate = self.gate_act(self.in_proj_z(x).reshape(out.shape).astype(f))
        out = (self.norm(out) * gate).astype(x.dtype)
        return self.out_proj(out.reshape(b, t, -1))


class Indexer(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig):
        super().__init__()
        self.n, self.d = cfg.indexer_n_heads, cfg.indexer_head_dim
        self.budget, self.group = cfg.indexer_budget, cfg.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(cfg.hidden_size, (self.n + 1) * self.d, bias=False)
        self.q_layernorm = ZeroCenteredRMSNorm(self.d, cfg.rms_norm_eps)
        self.k_layernorm = ZeroCenteredRMSNorm(self.d, cfg.rms_norm_eps)

    def __call__(self, x, cos, sin, counts, cache):
        """Boolean (B, T, S) attention mask, or None when the budget covers
        the whole history (every query then sees all of its past).

        The cache keeps the ungrouped keys and groups them again at every
        call: linear in the history, small beside the attention itself."""
        b, t, _ = x.shape
        qk = mx.stop_gradient(self.index_qk_proj(x))
        r = cos.shape[-1]
        tokens = mx.concatenate([qk[..., self.n * self.d:].astype(mx.float32),
                                 mx.broadcast_to(cos, (b, t, r)), mx.broadcast_to(sin, (b, t, r))], axis=-1)
        if cache.get("index") is not None:
            tokens = mx.concatenate([cache["index"], tokens], axis=1)
        cache["index"] = tokens
        s = tokens.shape[1]
        if counts is None:
            if s <= self.budget:
                return None
            counts = compression_counts(batch=b, length=s)
        q = self.q_layernorm(qk[..., :self.n * self.d].reshape(b, t, self.n, self.d))
        q = _apply_rope(q, cos[:, :, None].astype(q.dtype), sin[:, :, None].astype(q.dtype))
        groups, _ = compression_groups(tokens, counts, self.group)
        k = self.k_layernorm(groups[..., :self.d].mean(axis=2).astype(x.dtype))
        head = groups[:, :, 0]                    # a group is rotated by its first token's position
        k = _apply_rope(k, head[..., self.d:self.d + r].astype(k.dtype), head[..., self.d + r:].astype(k.dtype))
        return indexer_mask(indexer_scores(q, k), counts, self.budget, self.group, kv_length=s)


class SelectedAttention(nn.Module):
    """Gated grouped-query attention over the indexer's selection."""

    def __init__(self, cfg: Qwen4MoeConfig):
        super().__init__()
        self.n, self.nk, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h, bias = cfg.hidden_size, cfg.attention_bias
        self.q_proj = nn.Linear(h, 2 * self.n * self.d, bias=bias)      # query and output gate
        self.k_proj = nn.Linear(h, self.nk * self.d, bias=bias)
        self.v_proj = nn.Linear(h, self.nk * self.d, bias=bias)
        self.o_proj = nn.Linear(self.n * self.d, h, bias=bias)
        self.q_norm = ZeroCenteredRMSNorm(self.d, cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.d, cfg.rms_norm_eps)
        self.indexer = Indexer(cfg)

    def __call__(self, x, cos, sin, counts=None, cache=None):
        b, t, _ = x.shape
        cache = {} if cache is None else cache
        qg = self.q_proj(x).reshape(b, t, self.n, 2 * self.d)
        gate = qg[..., self.d:].reshape(b, t, -1)
        q = self.q_norm(qg[..., :self.d]).swapaxes(1, 2)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.nk, self.d)).swapaxes(1, 2)
        v = self.v_proj(x).reshape(b, t, self.nk, self.d).swapaxes(1, 2)
        c, s = cos[:, None].astype(x.dtype), sin[:, None].astype(x.dtype)
        q, k = _apply_rope(q, c, s), _apply_rope(k, c, s)
        if cache.get("k") is not None:
            k = mx.concatenate([cache["k"], k], axis=2)
            v = mx.concatenate([cache["v"], v], axis=2)
        cache["k"], cache["v"] = k, v
        total = k.shape[2]
        mask = self.indexer(x, cos, sin, counts, cache)
        if mask is None:
            if total == t:
                mask = "causal"
            elif t > 1:
                mask = mx.arange(total)[None, :] <= mx.arange(total - t, total)[:, None]
        else:
            # a padding token selects nothing; let it see itself so softmax stays finite
            empty = ~mask.any(axis=-1, keepdims=True)
            own = mx.arange(total)[None, :] == mx.arange(total - t, total)[:, None]
            mask = (mask | (empty & own))[:, None]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.d ** -0.5, mask=mask)
        out = out.swapaxes(1, 2).reshape(b, t, -1)
        return self.o_proj(out * mx.sigmoid(gate))


class SwiGLU(nn.Module):
    def __init__(self, h: int, i: int):
        super().__init__()
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Experts(nn.Module):
    def __init__(self, e: int, h: int, i: int):
        super().__init__()
        self.gate_up_proj = mx.random.normal((e, 2 * i, h)) * 0.02
        self.down_proj = mx.random.normal((e, h, i)) * 0.02


class SparseMoE(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig):
        super().__init__()
        h = cfg.hidden_size
        self.k, self.renorm = cfg.num_experts_per_tok, cfg.norm_topk_prob
        self.gate = nn.Linear(h, cfg.num_experts, bias=False)
        self.experts = Experts(cfg.num_experts, h, cfg.moe_intermediate_size)
        self.shared_expert = SwiGLU(h, cfg.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(h, 1, bias=False)

    def __call__(self, x):
        flat = x.reshape(-1, x.shape[-1])
        w, idx = topk_router(self.gate(flat), self.k, norm=self.renorm)
        y = moe_dispatch(flat, idx, w, self.experts.gate_up_proj, self.experts.down_proj)
        y = y + mx.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return y.reshape(x.shape)


class NGramTable(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig, layer_index: int):
        super().__init__()
        self._spec = NGramHash.build(
            vocab_size=cfg.vocab_size, ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram,
            vocab_size_base=cfg.ngram_vocab_size_base, eos_token_id=cfg.eos_token_id,
            seed=cfg.seed, layer_index=layer_index)
        rows = self._spec.table_rows(cfg.make_ngram_vocab_size_divisible_by)
        self.ngram_embedding = nn.Embedding(rows, cfg.ple_embed_dim // self._spec.heads)

    def __call__(self, ids, seq_idx=None, cache=None):
        keep = self._spec.ngram_size - 1
        context = None if cache is None else cache.get("tokens")
        out = ngram_embedding(ids, self.ngram_embedding.weight, self._spec, context=context, seq_idx=seq_idx)
        if cache is not None:
            seen = ids if context is None else mx.concatenate([context, ids], axis=1)
            cache["tokens"] = seen[:, -keep:]
        return out


class NGramFeatures(nn.Module):
    """Hashed n-gram features added to every stream: a value gated per
    stream by key/query agreement, plus a dilated causal convolution of it."""

    def __init__(self, cfg: Qwen4MoeConfig, layer_index: int):
        super().__init__()
        self.n, self.h = cfg.hc_count, cfg.hidden_size
        wide = self.n * self.h
        self.ple_embedding = NGramTable(cfg, layer_index)
        self.key_proj = nn.Linear(cfg.ple_embed_dim, wide, bias=False)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.h, bias=False)
        self.norm_key = ZeroCenteredRMSNorm(wide, cfg.rms_norm_eps, group=self.h)
        self.norm_query = ZeroCenteredRMSNorm(wide, cfg.rms_norm_eps, group=self.h)
        self.norm_conv = ZeroCenteredRMSNorm(wide, cfg.rms_norm_eps, group=self.h)
        self.conv1d = CausalDepthwiseConv(wide, cfg.ple_conv_kernel_size, dilation=cfg.ngram_size)

    def __call__(self, streams, ids, padding_mask=None, seq_idx=None, cache=None):
        emb = self.ple_embedding(ids, seq_idx, cache).astype(streams.dtype)
        agree = (self.norm_key(self.key_proj(emb)) * self.norm_query(streams)).reshape(
            *ids.shape, self.n, self.h).sum(axis=-1, keepdims=True) / math.sqrt(self.h)
        agree = mx.sqrt(mx.maximum(mx.abs(agree), 1e-6)) * mx.sign(agree)
        value = (mx.sigmoid(agree) * self.value_proj(emb)[..., None, :]).reshape(streams.shape)
        normed = _mask_tokens(self.norm_conv(value), padding_mask)
        conv, past = self.conv1d(normed, None if cache is None else cache.get("ple_conv"))
        if cache is not None:
            cache["ple_conv"] = past
        return (_mask_tokens(value, padding_mask) + conv).astype(streams.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig, index: int):
        super().__init__()
        self.is_linear = cfg.layer_types[index] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(cfg)
        else:
            self.self_attn = SelectedAttention(cfg)
        self.mlp = SparseMoE(cfg)
        self.has_ple = index + 1 in cfg.ple_layer_ids
        if self.has_ple:
            self.ple = NGramFeatures(cfg, sorted(cfg.ple_layer_ids).index(index + 1))
        self.attn_hyper_connection = GatedResidual(cfg)
        self.mlp_hyper_connection = GatedResidual(cfg)

    def __call__(self, streams, ids, cos, sin, counts=None, padding_mask=None, cache=None):
        if self.has_ple:
            streams = streams + self.ple(streams, ids, padding_mask, cache=cache)
        x, normed = self.attn_hyper_connection.read(streams)
        if self.is_linear:
            y = self.linear_attn(x, padding_mask, cache)
        else:
            y = self.self_attn(x, cos, sin, counts, cache)
        streams = self.attn_hyper_connection.write(streams, normed, y)
        x, normed = self.mlp_hyper_connection.read(streams)
        return self.mlp_hyper_connection.write(streams, normed, self.mlp(x))


class Qwen4MoeCausalLM(nn.Module):
    def __init__(self, cfg: Qwen4MoeConfig):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(cfg, inject=False)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def rotary(self, positions):
        """cos, sin (B, T, R) float32. ``positions`` (B, T) for text, or
        (3, B, T) for time/height/width interleaved over the frequencies."""
        cfg = self.config
        dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        inv = 1.0 / (cfg.rope_theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        if positions.ndim == 2:
            angles = positions[..., None].astype(mx.float32) * inv
        else:
            axis = [0] * (dim // 2)
            for a in (1, 2):
                for i in range(a, min(cfg.mrope_section[a] * 3, dim // 2), 3):
                    axis[i] = a
            angles = positions[mx.array(axis)].transpose(1, 2, 0).astype(mx.float32) * inv
        angles = mx.concatenate([angles, angles], axis=-1)
        return mx.cos(angles), mx.sin(angles)

    def make_cache(self) -> dict:
        """State for decoding in steps; pass the same object to every call."""
        return {"length": 0, "layers": [{} for _ in self.layers]}

    def hidden_states(self, input_ids, *, padding_mask=None, position_ids=None, cache=None):
        """(B, T, H) before ``lm_head``."""
        t = input_ids.shape[1]
        ids = input_ids
        counts = None
        if padding_mask is not None:
            if cache is not None:
                raise ValueError("decoding with a cache needs an unpadded batch")
            counts = compression_counts(padding_mask)
            ids = mx.where(padding_mask.astype(mx.bool_), input_ids, self.config.eos_token_id)
        start = 0 if cache is None else cache["length"]
        if position_ids is None:
            position_ids = mx.arange(start, start + t)[None]
        cos, sin = self.rotary(position_ids)
        streams = mx.tile(self.embed_tokens(input_ids), (1, 1, self.config.hc_count))
        for i, layer in enumerate(self.layers):
            streams = layer(streams, ids, cos, sin, counts, padding_mask,
                            None if cache is None else cache["layers"][i])
        if cache is not None:
            cache["length"] = start + t
        return self.hyper_connection_mixer.read(streams)[0]

    def __call__(self, input_ids, *, padding_mask=None, position_ids=None, cache=None):
        return self.lm_head(self.hidden_states(input_ids, padding_mask=padding_mask,
                                               position_ids=position_ids, cache=cache))


# ── weights ──────────────────────────────────────────────────────────────────

_SKIP = re.compile(r"^(mtp\.|model\.visual\.|visual\.)")
_CONSTANTS = re.compile(r"\.ple_embedding\.(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$")
_EXPERT = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$")
_SHARD = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")


def _rename(key: str) -> str:
    for prefix in ("model.language_model.", "language_model.model.", "model."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def load_weights_dict(model: Qwen4MoeCausalLM, weights: dict) -> None:
    """Copy a checkpoint's tensors into ``model``; every parameter must be
    covered with the right shape, and no text-model tensor may be left over."""
    params, shards, experts = {}, {}, {}
    for key, value in weights.items():
        if _SKIP.match(key):
            continue
        name = _rename(key)
        if _CONSTANTS.search(name):
            continue
        if m := _SHARD.match(name):
            shards.setdefault(m[1] + ".weight", {})[int(m[2])] = value
            continue
        if m := _EXPERT.match(name):                                # one tensor per expert
            experts.setdefault((m[1], m[3]), {})[int(m[2])] = value
            continue
        if name.endswith("conv1d.weight") and value.ndim == 3:      # (C, 1, kernel)
            value = value.squeeze(1)
        params[name] = value

    def in_order(name, parts):
        if sorted(parts) != list(range(len(parts))):
            raise ValueError(f"{name}: parts missing, have {sorted(parts)[:5]} ...")
        return [parts[i] for i in range(len(parts))]

    for name, parts in shards.items():
        params[name] = mx.concatenate(in_order(name, parts), axis=0)
    for base in {b for b, _ in experts}:
        g, u, d = (mx.stack(in_order(f"{base} {kind}", experts.get((base, kind), {})))
                   for kind in ("gate", "up", "down"))
        params[f"{base}.gate_up_proj"] = mx.concatenate([g, u], axis=1)
        params[f"{base}.down_proj"] = d
    check_coverage(model, params, "Qwen4-MoE")
    model.update(tree_unflatten(list(params.items())))


def load_qwen4_moe(path: str | Path) -> Qwen4MoeCausalLM:
    """Build the text model from a local checkpoint directory
    (``config.json`` and ``*.safetensors``). The whole model must fit in
    memory: Qwen4-35B-A3B is 123 GB."""
    path = Path(path)
    cfg = Qwen4MoeConfig.from_hf(json.loads((path / "config.json").read_text()))
    model = Qwen4MoeCausalLM(cfg)          # lazy: nothing is allocated before the copy
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(mx.load(str(file)))
    load_weights_dict(model, weights)
    return model


__all__ = ["Qwen4MoeCausalLM", "Qwen4MoeConfig", "load_qwen4_moe", "load_weights_dict"]
