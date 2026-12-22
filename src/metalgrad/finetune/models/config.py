"""Model config loaded from HuggingFace config.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    model_type: str = "llama"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    vocab_size: int = 128256
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    rope_scaling: dict | None = None
    # RMSNorm over the head dim of q and k before RoPE (Qwen3-TTS blocks)
    qk_norm: bool = False
    # second RMSNorm on each sub-layer output, before the residual (Ouro)
    sandwich_norm: bool = False

    def __post_init__(self):
        # head_dim is a real field (not a derived @property) so that an
        # explicit value in config.json survives from_json's field filter.
        # Fall back to the standard hidden_size / num_heads only when absent.
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        # Qwen2 architecture always uses bias on the q/k/v projections; HF
        # config.json encodes this in the architecture, not an explicit flag.
        if self.model_type == "qwen2":
            self.attention_bias = True

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        with open(path) as f:
            d = json.load(f)
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in fields})


KNOWN_CONFIGS = {
    "Qwen/Qwen2.5-0.5B": ModelConfig(
        model_type="qwen2", hidden_size=896, intermediate_size=4864,
        num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
        vocab_size=151936, max_position_embeddings=32768,
        rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
    ),
    "Qwen/Qwen2.5-1.5B": ModelConfig(
        model_type="qwen2", hidden_size=1536, intermediate_size=8960,
        num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2,
        vocab_size=151936, max_position_embeddings=32768,
        rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
    ),
    "meta-llama/Llama-3.2-1B-Instruct": ModelConfig(
        model_type="llama", hidden_size=2048, intermediate_size=8192,
        num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
        vocab_size=128256, max_position_embeddings=131072,
        rms_norm_eps=1e-5, rope_theta=500000.0, tie_word_embeddings=True,
        rope_scaling={"factor": 32.0, "high_freq_factor": 4.0,
                      "low_freq_factor": 1.0,
                      "original_max_position_embeddings": 8192,
                      "rope_type": "llama3"},
    ),
    "deepseek-ai/deepseek-coder-1.3b-base": ModelConfig(
        model_type="llama", hidden_size=2048, intermediate_size=5504,
        num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16,
        vocab_size=32256, max_position_embeddings=4096,
        rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False,
    ),
}
