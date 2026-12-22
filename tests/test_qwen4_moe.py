"""Qwen4-MoE text model on tiny random configurations.

Compared with `transformers` 5.28.0.dev0 `Qwen4MoeForCausalLM` (5 layers,
random weights, both checkpoint layouts): logits within 2.5e-6 on a scale
of 2.3 for plain, padded, 3-axis-position and step-by-step inputs, the
same loss, gradients of all parameters within 1.1e-3 relative. Here:
the properties that need no reference."""
from __future__ import annotations

import json

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from metalgrad.finetune.lora import apply_lora
from metalgrad.finetune.models import Qwen4MoeCausalLM, Qwen4MoeConfig, load_qwen4_moe
from metalgrad.finetune.sft import default_loss


def _model(seed=0, **kw):
    mx.random.seed(seed)
    base = {
        "vocab_size": 120, "hidden_size": 32, "num_hidden_layers": 4, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "mrope_section": (2, 1, 1),
        "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "num_experts": 6, "num_experts_per_tok": 2,
        "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16, "hc_count": 2,
        "hc_lowrank": 8, "ple_embed_dim": 32, "ngram_vocab_size_base": 100, "eos_token_id": 7,
        "make_ngram_vocab_size_divisible_by": 64}
    model = Qwen4MoeCausalLM(Qwen4MoeConfig(**(base | kw)))
    # the norms, convolutions start at zero gain / zero taps: randomise everything
    model.update(mx_tree(model, lambda k, v: v if "A_log" in k else mx.random.normal(v.shape) * 0.2))
    mx.eval(model.parameters())
    return model


def mx_tree(model, f):
    return tree_unflatten([(k, f(k, v)) for k, v in tree_flatten(model.parameters())])


IDS = np.random.default_rng(0).integers(0, 120, (2, 40))
IDS[0, 11] = 7


@pytest.mark.parametrize("budget", [8, 64])
@pytest.mark.parametrize("cut", [1, 13, 39])
def test_decoding_in_steps_equals_one_pass(budget, cut):
    m = _model(indexer_budget=budget)
    ids = mx.array(IDS)
    whole = np.array(m(ids))
    cache = m.make_cache()
    parts = [m(ids[:, :cut], cache=cache), m(ids[:, cut:cut + 5], cache=cache)]
    parts += [m(ids[:, t:t + 1], cache=cache) for t in range(cut + 5, 40)]
    assert np.allclose(np.array(mx.concatenate(parts, axis=1)), whole, atol=2e-5)


@pytest.mark.parametrize("budget", [8, 64])
def test_model_is_causal(budget):
    m = _model(indexer_budget=budget)
    other = IDS.copy()
    other[:, 25:] = (other[:, 25:] + 1) % 120
    a, b = np.array(m(mx.array(IDS))), np.array(m(mx.array(other)))
    assert np.allclose(a[:, :25], b[:, :25], atol=1e-5) and not np.allclose(a[:, 25:], b[:, 25:], atol=1e-3)


def test_left_padding_changes_nothing():
    m = _model()
    pad = 6
    ids = np.concatenate([np.full((1, pad), 3), IDS[:1]], axis=1)
    mask = np.ones_like(ids)
    mask[:, :pad] = 0
    pos = np.maximum(np.arange(ids.shape[1]) - pad, 0)[None]
    out = np.array(m(mx.array(ids), padding_mask=mx.array(mask), position_ids=mx.array(pos)))
    assert np.isfinite(out).all()
    assert np.allclose(out[:, pad:], np.array(m(mx.array(IDS[:1]))), atol=2e-5)
    with pytest.raises(ValueError):
        m(mx.array(ids), padding_mask=mx.array(mask), cache=m.make_cache())


def test_three_axis_positions_reduce_to_text_positions():
    m = _model()
    text = mx.arange(40)[None]
    a = m.rotary(text)
    b = m.rotary(mx.broadcast_to(text[None], (3, 1, 40)))
    assert all(np.array_equal(np.array(x), np.array(y)) for x, y in zip(a, b))


@pytest.mark.parametrize("split", [False, True])
def test_checkpoint_layouts(tmp_path, split):
    """Merged tensors as released, and one tensor per expert / one n-gram table."""
    m = _model()
    out = {"mtp.x.weight": mx.zeros((1,)), "model.visual.y.weight": mx.zeros((1,))}
    for k, v in tree_flatten(m.parameters()):
        key = k if k.startswith("lm_head") else f"model.language_model.{k}"
        if k.endswith("conv1d.weight"):
            v = v[:, None]
        if k.endswith("ngram_embedding.weight") and split:
            for i, part in enumerate(mx.split(v, 16)):              # 16 > 9: numeric order matters
                out[key.replace(".weight", f".shard_{i}.weight")] = part
        elif k.endswith("experts.gate_up_proj") and split:
            for e in range(v.shape[0]):
                g, u = mx.split(v[e], 2)
                out[key.replace("gate_up_proj", f"{e}.gate_proj.weight")] = g
                out[key.replace("gate_up_proj", f"{e}.up_proj.weight")] = u
        elif k.endswith("experts.down_proj") and split:
            for e in range(v.shape[0]):
                out[key.replace("down_proj", f"{e}.down_proj.weight")] = v[e]
        else:
            out[key] = v
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {k: mx.contiguous(v) for k, v in out.items()})
    text = {k: list(v) if isinstance(v, tuple) else v for k, v in vars(m.config).items()}
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": text.pop("rope_theta"),
                               "mrope_section": text.pop("mrope_section"),
                               "partial_rotary_factor": text.pop("partial_rotary_factor")}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    ids = mx.array(IDS)
    assert np.array_equal(np.array(load_qwen4_moe(tmp_path)(ids)), np.array(m(ids)))
    del out["lm_head.weight"]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {k: mx.contiguous(v) for k, v in out.items()})
    with pytest.raises(ValueError, match="lm_head"):
        load_qwen4_moe(tmp_path)


def test_unsupported_configs_are_refused():
    with pytest.raises(ValueError):
        Qwen4MoeConfig.from_hf({"rope_parameters": {"rope_type": "yarn"}})
    with pytest.raises(ValueError):
        Qwen4MoeConfig.from_hf({"hidden_act": "gelu"})
    assert Qwen4MoeConfig.from_hf({}).ple_layer_ids == []


def test_lora_on_attention_and_linear_attention_learns():
    m = _model()
    apply_lora(m, target_modules=("q_proj", "v_proj", "in_proj_qkv", "out_proj", "down_proj", "lm_head"), rank=8, alpha=16)
    names = [k for k, _ in tree_flatten(m.trainable_parameters())]
    assert names and all("lora_" in n for n in names)
    ids = mx.array(IDS)
    batch = {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}
    step = nn.value_and_grad(m, lambda b: default_loss(m, b))
    opt = optim.Adam(1e-2)
    losses = []
    for _ in range(25):
        loss, grads = step(batch)
        opt.update(m, grads)
        mx.eval(m.parameters(), opt.state)
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.5
