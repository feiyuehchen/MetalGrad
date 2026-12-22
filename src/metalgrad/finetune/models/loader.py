"""Load HuggingFace model weights into our CausalLM."""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .config import ModelConfig, KNOWN_CONFIGS
from .transformer import CausalLM


def _resolve_model_path(model_name_or_path: str) -> Path:
    """Resolve to local path: either a direct path or HuggingFace cache."""
    p = Path(model_name_or_path)
    if p.exists() and (p / "config.json").exists():
        return p

    for cache_dir in _hf_cache_dirs():
        repo_dir = cache_dir / f"models--{model_name_or_path.replace('/', '--')}"
        snapshots = repo_dir / "snapshots"
        if snapshots.exists():
            for snap in sorted(snapshots.iterdir(), reverse=True):
                if (snap / "config.json").exists():
                    return snap

    raise FileNotFoundError(
        f"Model '{model_name_or_path}' not found locally.\n"
        f"Download with: huggingface-cli download {model_name_or_path}"
    )


def _hf_cache_dirs() -> list[Path]:
    """Hub cache locations in huggingface_hub's own order of precedence:
    HF_HUB_CACHE, then HF_HOME/hub, then ~/.cache/huggingface/hub."""
    dirs = []
    if os.environ.get("HF_HUB_CACHE"):
        dirs.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        dirs.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    return dirs


def _hf_key_to_our_key(hf_key: str) -> str:
    """Map HuggingFace weight names to our model parameter names.

    HF:   model.layers.0.self_attn.q_proj.weight
    Ours: layers.0.self_attn.q_proj.weight

    HF:   model.embed_tokens.weight
    Ours: embed_tokens.weight

    HF:   model.norm.weight
    Ours: norm_weight

    HF:   lm_head.weight
    Ours: lm_head.weight
    """
    k = hf_key
    if k.startswith("model."):
        k = k[len("model."):]
    if k == "norm.weight":
        k = "norm_weight"
    for i_str in _layer_norm_suffixes:
        if k.endswith(i_str):
            k = k.replace(i_str, i_str.replace(".weight", "_weight"))
    return k


_layer_norm_suffixes = [
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
]


def load_model(
    model_name_or_path: str,
    bits: int | None = None,
    group_size: int = 64,
) -> tuple[CausalLM, ModelConfig]:
    """Load a HuggingFace model into our CausalLM.

    Args:
        model_name_or_path: HuggingFace model name or local path.
        bits: Quantize weights to this many bits (4 or 8). None = no quantization.
        group_size: Quantization group size.

    Returns:
        (model, config) tuple.
    """
    if model_name_or_path in KNOWN_CONFIGS:
        cfg = KNOWN_CONFIGS[model_name_or_path]
    else:
        model_path = _resolve_model_path(model_name_or_path)
        cfg = ModelConfig.from_json(model_path / "config.json")

    model = CausalLM(cfg)

    try:
        model_path = _resolve_model_path(model_name_or_path)
        weights = _load_weights(model_path)
    except FileNotFoundError:
        print(f"WARNING: Weights not found for {model_name_or_path}. "
              f"Model initialized with random weights.")
        if bits is not None:
            _quantize_safe(model, group_size=group_size, bits=bits)
        return model, cfg

    mapped = {}
    for hf_key, value in weights.items():
        our_key = _hf_key_to_our_key(hf_key)
        mapped[our_key] = value

    model.load_weights(list(mapped.items()), strict=False)

    if bits is not None:
        _quantize_safe(model, group_size=group_size, bits=bits)

    return model, cfg


def _quantize_safe(model: CausalLM, group_size: int = 64, bits: int = 4):
    """Quantize model but skip Embedding and lm_head (if tied)."""
    nn.quantize(
        model,
        group_size=group_size,
        bits=bits,
        class_predicate=lambda path, m: isinstance(m, nn.Linear) and "embed" not in path,
    )


def _load_weights(model_path: Path) -> dict[str, mx.array]:
    """Load weights from safetensors or pytorch bin files."""
    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if safetensor_files:
        weights = {}
        for sf in safetensor_files:
            weights.update(mx.load(str(sf)))
        return weights

    bin_files = sorted(model_path.glob("model*.bin"))
    if bin_files:
        weights = {}
        for bf in bin_files:
            weights.update(mx.load(str(bf)))
        return weights

    npz_files = sorted(model_path.glob("*.npz"))
    if npz_files:
        weights = {}
        for nf in npz_files:
            weights.update(dict(mx.load(str(nf))))
        return weights

    raise FileNotFoundError(
        f"No weight files (safetensors/bin/npz) found in {model_path}")


__all__ = ["load_model"]
