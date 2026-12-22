"""Model definitions using metalgrad ops."""
from .config import KNOWN_CONFIGS, ModelConfig
from .loader import load_model
from .looped import LoopedCausalLM, load_ouro, loopify
from .qwen3_tts import Qwen3TTSConfig, Qwen3TTSTalker, load_qwen3_tts
from .qwen4_moe import Qwen4MoeCausalLM, Qwen4MoeConfig, load_qwen4_moe
from .transformer import CausalLM

__all__ = [
           "KNOWN_CONFIGS",
           "CausalLM",
           "LoopedCausalLM",
           "ModelConfig",
           "Qwen3TTSConfig",
           "Qwen3TTSTalker",
           "Qwen4MoeCausalLM",
           "Qwen4MoeConfig",
           "load_model",
           "load_ouro",
           "load_qwen3_tts",
           "load_qwen4_moe",
           "loopify",
]
