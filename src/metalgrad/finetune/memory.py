"""OOM protection for Apple Silicon unified memory.

Apple Silicon shares memory between CPU and GPU — there's no separate
VRAM.  OOM kills the process (or worse, the system hangs).  This module
provides pre-flight checks and runtime monitoring.
"""
from __future__ import annotations

import os

import mlx.core as mx


def get_memory_mb() -> dict[str, float]:
    """Return Apple Silicon memory state in MB."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e6
    _get_active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
    _get_peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    metal_active = _get_active() / 1e6
    metal_peak = _get_peak() / 1e6
    return {
        "total_mb": total,
        "metal_active_mb": metal_active,
        "metal_peak_mb": metal_peak,
    }


def estimate_training_memory_mb(
    param_count: int,
    lora_param_count: int,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_layers: int,
    bits: int = 4,
    gradient_checkpointing: bool = True,
) -> dict[str, float]:
    """Rough memory estimate for QLoRA training."""
    # ``param_count`` is the POST-quantization parameter-element count: quantized
    # weights are uint32-packed (4 bytes/element, already encoding the int4/int8
    # packing), so the real footprint is ~4 bytes per counted element. Do NOT also
    # multiply by bits/8 — that double-applies the quantization discount and made
    # this OOM pre-flight under-count model memory ~8x.
    model_mb = param_count * 4 / 1e6
    lora_mb = lora_param_count * 2 / 1e6  # fp16
    optimizer_mb = lora_param_count * 2 * 2 / 1e6  # m + v in fp16
    activation_mb = batch_size * seq_len * hidden_dim * num_layers * 2 / 1e6
    # Gradient checkpointing (CausalLM.gradient_checkpointing) lowers the
    # activation peak: 28-36 % of the whole step's peak on a 12-layer toy
    # model (M3 Pro, B=2, T=512). That is one small model, not a constant,
    # so this pre-flight takes no discount and stays on the safe side.
    _ = gradient_checkpointing
    kv_cache_mb = batch_size * seq_len * hidden_dim * num_layers * 2 * 2 / 1e6
    total = model_mb + lora_mb + optimizer_mb + activation_mb + kv_cache_mb
    return {
        "model_mb": model_mb,
        "lora_mb": lora_mb,
        "optimizer_mb": optimizer_mb,
        "activation_mb": activation_mb,
        "kv_cache_mb": kv_cache_mb,
        "total_mb": total,
    }


def check_memory_budget(
    required_mb: float,
    safety_factor: float = 0.75,
):
    """Pre-flight check: fail early if not enough memory.

    Raises MemoryError with actionable suggestions if the estimate
    exceeds ``safety_factor`` of available system memory.
    """
    info = get_memory_mb()
    available = info["total_mb"] * safety_factor - info["metal_active_mb"]
    if required_mb > available:
        raise MemoryError(
            f"\nEstimated memory: {required_mb:.0f} MB, "
            f"available: {available:.0f} MB "
            f"(total {info['total_mb']:.0f} MB × {safety_factor} safety).\n"
            f"\nSuggestions:\n"
            f"  --bits 4              (use int4 quantization)\n"
            f"  --batch-size 1        (reduce batch size)\n"
            f"  --seq-len 256         (shorter sequences)\n"
            f"  --gradient-checkpointing  (recompute activations)\n"
            f"  --rank 8              (smaller LoRA rank)\n"
        )


def log_memory(step: int, loss: float, log_fn=print):
    """Log current memory usage at a training step."""
    info = get_memory_mb()
    log_fn(
        f"step {step:5d} | loss {loss:.4f} | "
        f"metal {info['metal_active_mb']:.0f}MB / "
        f"peak {info['metal_peak_mb']:.0f}MB"
    )


def clear_cache():
    """Clear MLX metal memory cache. Call periodically during training."""
    _clear = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
    _clear()


__all__ = [
    "get_memory_mb",
    "estimate_training_memory_mb",
    "check_memory_budget",
    "log_memory",
    "clear_cache",
]
