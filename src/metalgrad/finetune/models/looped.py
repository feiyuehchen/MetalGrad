"""Looped (weight-shared, recurrent-depth) decoder-only LM.

Layout::

    embed -> prelude (run once) -> [loop block] x n_loops -> coda (run once)
          -> output norm -> lm_head

The loop block is a list of ordinary transformer blocks whose weights
are reused on every pass. Two ways to get one:

  - `loopify` converts a standard `CausalLM`: a contiguous run of layers
    is tied into one shared block (the mean of the tied layers), and each
    loop gets a LoRA adapter initialised from the truncated SVD of what
    that loop's original layer lost (Relaxed Recursive Transformers,
    arXiv 2410.20672). At full rank the conversion is exact.
  - `load_ouro` loads a natively looped checkpoint (Ouro, arXiv
    2510.25741): no prelude or coda, the output norm applied after every
    loop and fed back in, and a learned early-exit gate.

LoRA on the loop block is either shared across loops (`apply_lora`) or
per loop (`apply_loop_lora`, `LoopLoRALinear`).
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np

from metalgrad.ops import rms_norm
from metalgrad.finetune.lora import (
    LoopLoRALinear, _set_nested_attr, _walk_modules, loop_aware_modules,
    set_loop, unfreeze_adapters,
)
from .config import ModelConfig
from .transformer import CausalLM, TransformerBlock, causal_mask, run_blocks

_SVD_F64_MAX = 1 << 20

_NORM_KEYS = (
    "input_layernorm_weight", "post_attention_layernorm_weight",
    "input_layernorm_2_weight", "post_attention_layernorm_2_weight",
)


class LoopedCausalLM(nn.Module):
    """Decoder-only LM with a weight-shared block run ``n_loops`` times.

    Args:
        cfg: block and vocabulary config (``num_hidden_layers`` is unused).
        n_prelude, n_loop_layers, n_coda: layers run once before the loop,
            layers in the shared block, layers run once after it.
        n_loops: how many times the shared block runs.
        norm_each_loop: apply the output norm after every loop and feed
            the normed state to the next one (Ouro). Otherwise the norm
            runs once, after the coda.
        exit_gate: add the per-loop early-exit gate (a linear to 1 logit).
    """

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        n_loop_layers: int,
        n_loops: int,
        n_prelude: int = 0,
        n_coda: int = 0,
        norm_each_loop: bool = False,
        exit_gate: bool = False,
    ):
        super().__init__()
        if n_loops < 1 or n_loop_layers < 1:
            raise ValueError("n_loops and n_loop_layers must be >= 1")
        if norm_each_loop and n_coda:
            raise ValueError("norm_each_loop models have no coda")
        self.cfg = cfg
        self.n_loops = n_loops
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.prelude = [TransformerBlock(cfg) for _ in range(n_prelude)]
        self.loop = [TransformerBlock(cfg) for _ in range(n_loop_layers)]
        self.coda = [TransformerBlock(cfg) for _ in range(n_coda)]
        self.norm_weight = mx.ones(cfg.hidden_size)
        self._eps = cfg.rms_norm_eps
        self._norm_each_loop = norm_each_loop
        self.early_exit_gate = nn.Linear(cfg.hidden_size, 1) if exit_gate else None
        self.lm_head = None if cfg.tie_word_embeddings else \
            nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.gradient_checkpointing = False

    # ── trunk ────────────────────────────────────────────────────────────

    def loop_states(
        self,
        input_ids: mx.array,
        mask: mx.array | None = None,
        offset: int = 0,
        n_loops: int | None = None,
    ) -> list[mx.array]:
        """Final hidden state as it would be if the model stopped after
        loop 1, 2, ..., n: a list of (B, T, hidden), each already through
        the coda and the output norm. ``n_loops`` overrides the model's
        loop count (fewer loops = a shallower model, same weights)."""
        n = self.n_loops if n_loops is None else n_loops
        ckpt = self.gradient_checkpointing
        h = self.embed_tokens(input_ids)
        mask = causal_mask(h) if mask is None else mask
        h = run_blocks(self.prelude, h, mask, offset, ckpt)

        aware = loop_aware_modules_of(self.loop)
        states = []
        for i in range(n):
            set_loop(aware, i)
            h = run_blocks(self.loop, h, mask, offset, ckpt)
            if self._norm_each_loop:
                h = rms_norm(h, self.norm_weight, self._eps)
                states.append(h)
            elif i == n - 1:
                out = run_blocks(self.coda, h, mask, offset, ckpt)
                states.append(rms_norm(out, self.norm_weight, self._eps))
        return states

    def hidden_states(self, input_ids, mask=None, offset=0, n_loops=None) -> mx.array:
        """Final hidden states (B, T, hidden) after the last loop."""
        return self.loop_states(input_ids, mask, offset, n_loops)[-1]

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        if self.lm_head is not None:
            return self.lm_head(h)
        return h @ self.embed_tokens.weight.T

    def exit_distribution(self, states: list[mx.array]) -> mx.array:
        """Per-token probability of exiting after each loop, (B, T, n).

        ``lambda_i = sigmoid(gate(h_i))``; the mass that has not exited
        yet is carried forward and the last loop takes what is left."""
        if self.early_exit_gate is None:
            raise ValueError("this model has no early-exit gate")
        remaining = None
        pdf = []
        for i, h in enumerate(states):
            lam = mx.sigmoid(self.early_exit_gate(h).squeeze(-1).astype(mx.float32))
            if remaining is None:
                remaining = mx.ones_like(lam)
            if i < len(states) - 1:
                pdf.append(lam * remaining)
                remaining = remaining * (1.0 - lam)
            else:
                pdf.append(remaining)
        return mx.stack(pdf, axis=-1)

    def __call__(
        self,
        input_ids: mx.array,
        mask: mx.array | None = None,
        offset: int = 0,
        *,
        n_loops: int | None = None,
        exit: str = "last",
    ) -> mx.array:
        """Logits (B, T, V).

        exit="last": logits of the final loop.
        exit="expected": logits of every loop averaged with the early-exit
            distribution (what Ouro's own training loss uses); needs the
            exit gate and costs one vocabulary projection per loop.
        """
        states = self.loop_states(input_ids, mask, offset, n_loops)
        if exit == "last":
            return self.logits_from_hidden(states[-1])
        if exit != "expected":
            raise ValueError(f"exit must be 'last' or 'expected', got {exit!r}")
        pdf = self.exit_distribution(states)
        logits = None
        for i, h in enumerate(states):
            step = self.logits_from_hidden(h)
            w = pdf[..., i:i + 1].astype(step.dtype)
            logits = step * w if logits is None else logits + step * w
        return logits

    @property
    def num_params(self) -> int:
        return sum(p.size for _, p in mlx.utils.tree_flatten(self.parameters()))

    @property
    def effective_depth(self) -> int:
        """Number of block applications in one forward pass."""
        return len(self.prelude) + len(self.loop) * self.n_loops + len(self.coda)


def loop_aware_modules_of(blocks) -> list:
    found = []
    for b in blocks:
        found += loop_aware_modules(b)
    return found


# ── standard LM -> looped LM ─────────────────────────────────────────────────

def _linear_weight(lin) -> np.ndarray:
    return np.array(lin.weight.astype(mx.float32))


def _svd_adapter(residuals: list[np.ndarray], rank: int, scale: float):
    """Rank-``rank`` factors of each residual (out, in) so that
    ``A[i] @ B[i] * scale`` is the best rank-r fit of ``residual[i].T``."""
    a_all, b_all = [], []
    for r in residuals:
        # float64 for small matrices (exact at full rank); float32 for
        # LM-sized ones, where the double-precision SVD takes minutes
        dt = np.float64 if r.size <= _SVD_F64_MAX else np.float32
        u, s, vt = np.linalg.svd(r.T.astype(dt), full_matrices=False)
        root = np.sqrt(s[:rank] / scale)
        a_all.append(u[:, :rank] * root)            # (in, rank)
        b_all.append(root[:, None] * vt[:rank])     # (rank, out)
    return np.stack(a_all), np.stack(b_all)


def loopify(
    model: CausalLM,
    *,
    start: int,
    end: int,
    n_loops: int,
    rank: int = 16,
    alpha: float | None = None,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"),
    init: str = "svd",
    per_loop_norms: bool = True,
) -> LoopedCausalLM:
    """Turn layers ``[start, end)`` of a standard LM into one shared block
    run ``n_loops`` times; layers before and after stay as prelude and coda.

    The block has ``(end - start) / n_loops`` layers. Block layer ``k``
    takes the mean weight of original layers ``start + j*s + k`` over the
    loops ``j`` (``s`` = block size), and loop ``j`` gets its own adapter
    on every linear named in ``target_modules``:

      init="svd":  rank-``rank`` SVD of (original layer - shared mean), so
                   the looped model starts as the best low-rank fit of the
                   original. With rank >= min(in, out) it is exact.
      init="zero": standard LoRA init; the model starts as the pure
                   weight-shared (mean) model.

    Linears not in ``target_modules`` are plainly averaged. Norm weights
    stay per loop (``per_loop_norms``, a few thousand numbers) or are
    averaged. The result is frozen except for the adapters. The source
    model must not be quantized or already carry adapters; quantize the
    result afterwards if needed.

    ``alpha`` defaults to ``rank`` (scale 1).
    """
    n_layers = len(model.layers)
    if not (0 <= start < end <= n_layers):
        raise ValueError(f"need 0 <= start < end <= {n_layers}")
    span = end - start
    if span % n_loops:
        raise ValueError(f"{span} layers cannot be split into {n_loops} equal loops")
    if init not in ("svd", "zero"):
        raise ValueError("init must be 'svd' or 'zero'")
    size = span // n_loops
    alpha = float(rank) if alpha is None else alpha
    scale = alpha / rank
    cfg = model.cfg

    looped = LoopedCausalLM(cfg, n_prelude=start, n_loop_layers=size,
                            n_loops=n_loops, n_coda=n_layers - end)
    looped.embed_tokens = model.embed_tokens
    looped.norm_weight = model.norm_weight
    looped.lm_head = model.lm_head
    looped.prelude = list(model.layers[:start])
    looped.coda = list(model.layers[end:])

    for k in range(size):
        group = [model.layers[start + j * size + k] for j in range(n_loops)]
        block = looped.loop[k]
        linears = [(name, m) for name, m in _walk_modules(group[0])
                   if isinstance(m, nn.Linear)]
        if any(isinstance(m, nn.QuantizedLinear) or hasattr(m, "lora_a")
               for g in group for _, m in _walk_modules(g)):
            raise ValueError("loopify needs a plain (unquantized, adapter-free) model")

        for name, first in linears:
            members = [_get_nested_attr(g, name) for g in group]
            dtype = first.weight.dtype
            ws = [_linear_weight(m) for m in members]
            mean_w = np.mean(ws, axis=0)
            shared = _get_nested_attr(block, name)
            shared.weight = mx.array(mean_w).astype(dtype)
            if "bias" in first:
                shared.bias = mx.mean(
                    mx.stack([m.bias.astype(mx.float32) for m in members]), axis=0
                ).astype(dtype)
            if name.rsplit(".", 1)[-1] not in target_modules:
                continue
            wrapped = LoopLoRALinear(shared, n_loops, rank=rank, alpha=alpha)
            if init == "svd":
                a, b = _svd_adapter([w - mean_w for w in ws], rank, scale)
                wrapped.lora_a = mx.array(a.astype(np.float32)).astype(dtype)
                wrapped.lora_b = mx.array(b.astype(np.float32)).astype(dtype)
            _set_nested_attr(block, name, wrapped)

        for key in _NORM_KEYS + ("self_attn.q_norm_weight", "self_attn.k_norm_weight"):
            if not _has_nested_attr(group[0], key):
                continue
            stack = mx.stack([_get_nested_attr(g, key) for g in group])
            if key.startswith("self_attn.") or not per_loop_norms:
                value = mx.mean(stack.astype(mx.float32), axis=0).astype(stack.dtype)
            else:
                value = stack                       # (n_loops, hidden)
            _set_nested_attr(block, key, value)

    looped.freeze()
    unfreeze_adapters(looped)
    mx.eval(looped.parameters())
    return looped


def _get_nested_attr(obj, dotted: str):
    for p in dotted.split("."):
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj


def _has_nested_attr(obj, dotted: str) -> bool:
    for p in dotted.split("."):
        if p.isdigit():
            obj = obj[int(p)]
        elif p in obj:
            obj = obj[p]
        else:
            return False
    return True


# ── Ouro (natively looped) ───────────────────────────────────────────────────

def ouro_config(path: str | Path) -> tuple[ModelConfig, int]:
    """(block config, number of loops) from an Ouro ``config.json``."""
    import json
    with open(path) as f:
        d = json.load(f)
    if d.get("model_type") != "ouro":
        raise ValueError(f"{path}: model_type is {d.get('model_type')!r}, not 'ouro'")
    if "sliding_attention" in d.get("layer_types", []):
        raise NotImplementedError("sliding-window Ouro layers are not supported")
    cfg = ModelConfig.from_json(path)
    cfg.sandwich_norm = True
    return cfg, int(d.get("total_ut_steps", 4))


def _ouro_key(hf_key: str) -> str | None:
    """Ouro state-dict key -> LoopedCausalLM parameter name."""
    k = hf_key[len("model."):] if hf_key.startswith("model.") else hf_key
    if k == "norm.weight":
        return "norm_weight"
    if k.startswith("layers."):
        k = "loop." + k[len("layers."):]
        for norm in ("input_layernorm", "post_attention_layernorm",
                     "input_layernorm_2", "post_attention_layernorm_2"):
            if k.endswith(f".{norm}.weight"):
                return k[: -len(".weight")] + "_weight"
    return k


def load_ouro(
    model_name_or_path: str,
    bits: int | None = None,
    group_size: int = 64,
) -> tuple[LoopedCausalLM, ModelConfig]:
    """Load an Ouro checkpoint (e.g. ``ByteDance/Ouro-1.4B``) from a local
    directory or the Hugging Face cache. Every checkpoint tensor must map
    to a model parameter and the reverse; a mismatch raises.

    The Ouro tokenizer is a plain ``tokenizer.json`` and needs no remote code.
    """
    from .loader import _load_weights, _quantize_safe, _resolve_model_path

    path = _resolve_model_path(model_name_or_path)
    cfg, n_loops = ouro_config(path / "config.json")
    model = LoopedCausalLM(cfg, n_loop_layers=cfg.num_hidden_layers,
                           n_loops=n_loops, norm_each_loop=True, exit_gate=True)
    mapped = {_ouro_key(k): v for k, v in _load_weights(path).items()}
    check_coverage(model, mapped, str(path))
    model.load_weights(list(mapped.items()), strict=True)
    if bits is not None:
        _quantize_safe(model, group_size=group_size, bits=bits)
    return model, cfg


def check_coverage(model: nn.Module, weights: dict, source: str) -> None:
    """Raise unless ``weights`` and the model's parameters have the same
    names and shapes (so no parameter is silently left at its init)."""
    params = dict(mlx.utils.tree_flatten(model.parameters()))
    missing = sorted(set(params) - set(weights))
    extra = sorted(set(weights) - set(params))
    bad = sorted(k for k in set(params) & set(weights)
                 if tuple(params[k].shape) != tuple(weights[k].shape))
    if missing or extra or bad:
        raise ValueError(
            f"{source}: checkpoint does not match the model. "
            f"missing={missing[:5]} ({len(missing)}), "
            f"unexpected={extra[:5]} ({len(extra)}), "
            f"shape mismatch={bad[:5]} ({len(bad)})")


__all__ = ["LoopedCausalLM", "loopify", "load_ouro", "ouro_config", "check_coverage"]
