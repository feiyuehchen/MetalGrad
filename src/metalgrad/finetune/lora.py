"""LoRA / QLoRA adapter for MLX models.

LoRALinear wraps an nn.Linear or nn.QuantizedLinear with a low-rank
adapter.  Forward: ``y = base(x) + (x @ A) @ B * scale``.
Gradients flow only through A and B; the base weight stays frozen.

Usage::

    from metalgrad.finetune.lora import apply_lora, save_lora, load_lora

    model = load_my_model(...)
    apply_lora(model, target_modules=["q_proj", "v_proj", "gate_proj", "up_proj"],
               rank=16, bits=4)
    # train ...
    save_lora(model, "lora_weights.npz")
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.utils


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen base linear layer."""

    def __init__(
        self,
        base: nn.Linear | nn.QuantizedLinear,
        rank: int = 16,
        alpha: float = 16.0,
    ):
        super().__init__()
        if isinstance(base, nn.QuantizedLinear):
            in_dim = base.weight.shape[1] * (32 // base.bits)
            out_dim = base.weight.shape[0]
            compute_dtype = base.scales.dtype
        else:
            in_dim = base.weight.shape[1]
            out_dim = base.weight.shape[0]
            compute_dtype = base.weight.dtype

        # Match the base layer's compute dtype (bf16/fp16 for a quantized base).
        # If the adapters were fp32, ``x @ lora_a`` would promote activations to
        # fp32 and run the entire rest of the forward in fp32 — defeating QLoRA's
        # low-precision memory/throughput win.
        self.base = base
        self.lora_a = (mx.random.normal((in_dim, rank)) * (1.0 / math.sqrt(rank))).astype(compute_dtype)
        self.lora_b = mx.zeros((rank, out_dim), dtype=compute_dtype)
        self.scale = alpha / rank

    def __call__(self, x: mx.array) -> mx.array:
        y_base = self.base(x)
        lora_out = (x @ self.lora_a) @ self.lora_b * self.scale
        return y_base + lora_out


def _walk_modules(model: nn.Module, prefix: str = ""):
    """Yield (dotted_name, module) for every submodule in the tree."""
    for name, child in model.children().items():
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Module):
            yield full, child
            yield from _walk_modules(child, full)
        elif isinstance(child, (list, tuple)):
            for i, item in enumerate(child):
                if isinstance(item, nn.Module):
                    idx_name = f"{full}.{i}"
                    yield idx_name, item
                    yield from _walk_modules(item, idx_name)


def _set_nested_attr(obj, dotted_name: str, value):
    """Set model.a.b.c = value given 'a.b.c'."""
    parts = dotted_name.split(".")
    for p in parts[:-1]:
        if p.isdigit():
            obj = obj[int(p)]
        else:
            obj = getattr(obj, p)
    leaf = parts[-1]
    if leaf.isdigit():
        obj[int(leaf)] = value
    else:
        setattr(obj, leaf, value)


def apply_lora(
    model: nn.Module,
    target_modules: Sequence[str] = ("q_proj", "v_proj", "gate_proj", "up_proj"),
    rank: int = 16,
    alpha: float = 16.0,
    bits: int | None = None,
    group_size: int = 64,
) -> int:
    """Walk the model tree, wrap target linear layers with LoRA adapters.

    1. If ``bits`` is not None, quantize nn.Linear layers first (skipping
       embeddings). Typically ``load_model(..., bits=4)`` already handles
       quantization, so leave ``bits=None`` here.
    2. For modules whose leaf name is in ``target_modules``, wrap the
       linear with a LoRALinear adapter.
    3. Freeze everything, then unfreeze only LoRA adapter parameters.

    Returns the number of trainable LoRA parameters.
    """
    if bits is not None:
        nn.quantize(
            model, group_size=group_size, bits=bits,
            class_predicate=lambda path, m: isinstance(m, nn.Linear) and "embed" not in path,
        )

    lora_count = 0
    replacements: list[tuple[str, LoRALinear]] = []

    for name, module in _walk_modules(model):
        if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        if leaf_name not in target_modules:
            continue
        wrapped = LoRALinear(module, rank=rank, alpha=alpha)
        replacements.append((name, wrapped))
        lora_count += wrapped.lora_a.size + wrapped.lora_b.size

    for name, wrapped in replacements:
        _set_nested_attr(model, name, wrapped)

    model.freeze()
    for _, module in _walk_modules(model):
        if isinstance(module, LoRALinear):
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    return lora_count


def trainable_count(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.size for _, p in mlx.utils.tree_flatten(model.parameters()))
    trainable = sum(p.size for _, p in mlx.utils.tree_flatten(model.trainable_parameters()))
    return trainable, total


def merge_lora(model: nn.Module):
    """Merge LoRA adapters back into base weights (dequantize if needed)."""
    replacements = []
    for name, module in _walk_modules(model):
        if not isinstance(module, LoRALinear):
            continue
        base = module.base
        delta = (module.lora_a @ module.lora_b) * module.scale

        if isinstance(base, nn.QuantizedLinear):
            w_full = mx.dequantize(
                base.weight, base.scales, base.biases,
                base.group_size, base.bits,
            )
            w_merged = w_full + delta.T
            new_linear = nn.Linear(w_merged.shape[1], w_merged.shape[0],
                                   bias="bias" in dict(mlx.utils.tree_flatten(base.parameters())))
            new_linear.weight = w_merged
            if hasattr(base, "bias") and base.bias is not None:
                new_linear.bias = base.bias
        else:
            base.weight = base.weight + delta.T
            new_linear = base

        replacements.append((name, new_linear))

    for name, new in replacements:
        _set_nested_attr(model, name, new)


def save_lora(model: nn.Module, path: str | Path):
    """Save only LoRA adapter weights."""
    weights = {}
    for name, value in mlx.utils.tree_flatten(model.parameters()):
        if "lora_a" in name or "lora_b" in name:
            weights[name] = value
    # create the directory: a missing `outputs/` must not cost a finished run
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mx.savez(str(path), **weights)


def load_lora(model: nn.Module, path: str | Path):
    """Load LoRA adapter weights."""
    data = dict(mlx.utils.tree_flatten(mx.load(str(path))))
    model_params = dict(mlx.utils.tree_flatten(model.parameters()))
    updates = {}
    loaded = 0
    for key, value in data.items():
        if key in model_params:
            updates[key] = value
            loaded += 1
    if loaded == 0:
        raise ValueError(f"no matching LoRA parameters found in {path}")
    # strict=False: we are loading only the LoRA-adapter subset, not every
    # model parameter, so the default strict=True would raise.
    model.load_weights(list(updates.items()), strict=False)


__all__ = [
    "LoRALinear", "apply_lora", "trainable_count",
    "merge_lora", "save_lora", "load_lora",
]
