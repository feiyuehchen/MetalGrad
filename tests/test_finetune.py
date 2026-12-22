"""Fine-tuning stack on a tiny random-weight model: no download, no
tokenizer, a few seconds. Covers LoRA / QLoRA, padding, SFT, DPO, PPO,
gradient checkpointing and the weight loader."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.utils
import numpy as np
from mlx import nn

from metalgrad.finetune.data import IGNORE_INDEX, batch_iterator
from metalgrad.finetune.dpo import (
    DPOConfig,
    compute_log_probs,
    dpo_loss,
    precompute_ref_logprobs,
    train_dpo,
)
from metalgrad.finetune.lora import (
    LoRALinear,
    apply_lora,
    load_lora,
    merge_lora,
    save_lora,
    trainable_count,
)
from metalgrad.finetune.models import CausalLM, ModelConfig, load_model
from metalgrad.finetune.models.loader import _hf_cache_dirs, _resolve_model_path
from metalgrad.finetune.ppo import PPOConfig, ValueHead, train_ppo
from metalgrad.finetune.sft import SFTConfig, evaluate, train_sft
from metalgrad.ops import cross_entropy

VOCAB = 128


def _cfg(**kw) -> ModelConfig:
    base = dict(model_type="llama", hidden_size=64, intermediate_size=128,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                vocab_size=VOCAB, max_position_embeddings=256, rope_theta=10000.0,
                tie_word_embeddings=True)
    base.update(kw)
    return ModelConfig(**base)


def _model(seed=0, **kw) -> CausalLM:
    mx.random.seed(seed)
    model = CausalLM(_cfg(**kw))
    mx.eval(model.parameters())
    return model


def _randomise_lora_b(model, seed=1, scale=0.05):
    """lora_b starts at zero (adapter = identity); give it values so the
    adapter path is actually exercised."""
    mx.random.seed(seed)
    for _, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.lora_b = (mx.random.normal(mod.lora_b.shape) * scale).astype(mod.lora_b.dtype)


def _seq(rng, n):
    toks = rng.integers(0, VOCAB, n + 1)
    return {"input_ids": mx.array(toks[:-1].astype(np.int32)),
            "labels": mx.array(toks[1:].astype(np.int32))}


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# ── data ────────────────────────────────────────────────────────────────────

def test_batch_iterator_pads_labels_with_ignore_index():
    rng = np.random.default_rng(0)
    samples = [_seq(rng, 5), _seq(rng, 9)]
    (batch,) = list(batch_iterator(samples, 2, shuffle=False))
    assert batch["input_ids"].shape == (2, 9) and batch["labels"].shape == (2, 9)
    assert batch["labels"][0, 5:].tolist() == [IGNORE_INDEX] * 4
    assert batch["input_ids"][0, 5:].tolist() == [0] * 4
    assert batch["labels"][0, :5].tolist() == samples[0]["labels"].tolist()
    assert IGNORE_INDEX not in batch["labels"][1].tolist()


def test_padded_batch_loss_is_the_token_weighted_mean():
    """Padding must not move the loss, and a real label equal to 0 (the
    old pad marker) must count."""
    model = _model()
    rng = np.random.default_rng(1)
    short, long = _seq(rng, 5), _seq(rng, 9)
    short["labels"] = mx.array([0, 0, 7, 0, 3], dtype=mx.int32)     # token id 0 is real
    (batch,) = list(batch_iterator([short, long], 2, shuffle=False))
    padded = float(cross_entropy(model(batch["input_ids"]), batch["labels"],
                                 ignore_index=IGNORE_INDEX))
    sums = [float(cross_entropy(model(s["input_ids"][None]), s["labels"][None],
                                reduction="sum")) for s in (short, long)]
    assert abs(padded - sum(sums) / 14) < 1e-5, (padded, sum(sums) / 14)


def test_dpo_log_probs_ignore_padding():
    model = _model()
    rng = np.random.default_rng(2)
    a, b = _seq(rng, 4), _seq(rng, 10)
    (batch,) = list(batch_iterator([a, b], 2, shuffle=False))
    batched = compute_log_probs(model, batch["input_ids"], batch["labels"])
    alone = [float(compute_log_probs(model, s["input_ids"][None], s["labels"][None])[0])
             for s in (a, b)]
    assert batched.shape == (2,)
    assert abs(float(batched[0]) - alone[0]) < 1e-4 and abs(float(batched[1]) - alone[1]) < 1e-4
    assert alone[0] < 0 and alone[1] < 0


# ── LoRA / QLoRA ────────────────────────────────────────────────────────────

def test_apply_lora_freezes_everything_but_the_adapters():
    model = _model()
    n = apply_lora(model, rank=4)
    names = [k for k, _ in mlx.utils.tree_flatten(model.trainable_parameters())]
    assert names and all(k.endswith(("lora_a", "lora_b")) for k in names)
    trainable, total = trainable_count(model)
    assert trainable == n and trainable < total
    # 2 layers x (q_proj, v_proj, gate_proj, up_proj) x (A, B)
    assert len(names) == 2 * 4 * 2


def test_lora_starts_as_identity_and_trains_only_adapters():
    model = _model()
    ids = mx.array(np.random.default_rng(3).integers(0, VOCAB, (2, 8)).astype(np.int32))
    before = model(ids)
    mx.eval(before)
    apply_lora(model, rank=4)
    assert float(mx.abs(model(ids) - before).max()) == 0.0
    _randomise_lora_b(model)
    assert float(mx.abs(model(ids) - before).max()) > 1e-4


def test_save_load_and_merge_lora():
    rng = np.random.default_rng(4)
    ids = mx.array(rng.integers(0, VOCAB, (2, 8)).astype(np.int32))
    model = _model(seed=5)
    apply_lora(model, rank=4)
    _randomise_lora_b(model)
    expected = model(ids)
    mx.eval(expected)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "outputs" / "run1" / "adapter.npz"     # directory does not exist yet
        save_lora(model, path)
        fresh = _model(seed=5)
        apply_lora(fresh, rank=4)
        assert float(mx.abs(fresh(ids) - expected).max()) > 1e-4
        load_lora(fresh, path)
        assert float(mx.abs(fresh(ids) - expected).max()) == 0.0

    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for _, m in model.named_modules())
    err = float(mx.abs(model(ids) - expected).max()) / float(mx.abs(expected).max())
    assert err < 1e-5, err


def test_qlora_int4_forward_and_adapter_gradients():
    model = _model()
    nn.quantize(model, group_size=64, bits=4,
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and "embed" not in p)
    apply_lora(model, rank=4)
    _randomise_lora_b(model)
    adapters = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert adapters and all(isinstance(m.base, nn.QuantizedLinear) for m in adapters)
    assert all(m.lora_a.dtype == m.base.scales.dtype for m in adapters)
    rng = np.random.default_rng(6)
    ids = mx.array(rng.integers(0, VOCAB, (2, 8)).astype(np.int32))
    labels = mx.array(rng.integers(0, VOCAB, (2, 8)).astype(np.int32))
    loss, grads = nn.value_and_grad(model, lambda m: cross_entropy(m(ids), labels))(model)
    flat = dict(mlx.utils.tree_flatten(grads))
    assert math.isfinite(float(loss))
    assert all(k.endswith(("lora_a", "lora_b")) for k in flat)
    assert all(bool(mx.all(mx.isfinite(g))) for g in flat.values())
    assert any(float(mx.abs(g).max()) > 0 for g in flat.values())


# ── gradient checkpointing ──────────────────────────────────────────────────

def test_gradient_checkpointing_gives_the_same_gradients():
    rng = np.random.default_rng(7)
    ids = mx.array(rng.integers(0, VOCAB, (2, 10)).astype(np.int32))
    labels = mx.array(rng.integers(0, VOCAB, (2, 10)).astype(np.int32))

    def loss(m):
        return cross_entropy(m(ids), labels)

    for lora in (False, True):
        model = _model(seed=8, num_hidden_layers=3)
        if lora:
            apply_lora(model, rank=4)
            _randomise_lora_b(model)
        model.gradient_checkpointing = False
        l0, g0 = nn.value_and_grad(model, loss)(model)
        model.gradient_checkpointing = True
        l1, g1 = nn.value_and_grad(model, loss)(model)
        f0, f1 = dict(mlx.utils.tree_flatten(g0)), dict(mlx.utils.tree_flatten(g1))
        assert f0.keys() == f1.keys() and len(f0) > 0
        assert abs(float(l0) - float(l1)) < 1e-6
        for k in f0:
            scale = max(float(mx.abs(f0[k]).max()), 1e-12)
            assert float(mx.abs(f0[k] - f1[k]).max()) / scale < 1e-5, k
        assert all(float(mx.abs(v).max()) > 0 for v in f0.values())
    # single-token input: no causal mask is built
    one = mx.array([[3]], dtype=mx.int32)
    assert model(one).shape == (1, 1, VOCAB)


# ── trainers ────────────────────────────────────────────────────────────────

def test_sft_reduces_the_loss():
    """Memorise 4 sequences of unequal length (so batches are padded),
    with gradient accumulation and checkpointing on."""
    rng = np.random.default_rng(9)
    data = [_seq(rng, n) for n in (6, 10, 8, 12)]
    model = _model(seed=10)
    apply_lora(model, rank=8)
    cfg = SFTConfig(lr=2e-2, warmup_steps=2, epochs=12, batch_size=2,
                    gradient_accumulation=2, gradient_checkpointing=True,
                    log_every=1000, eval_every=10 ** 6, weight_decay=0.0)
    before = evaluate(model, data, cfg)
    steps = _quiet(train_sft, model, data, cfg=cfg)
    after = evaluate(model, data, cfg)
    assert model.gradient_checkpointing is True
    assert steps == 12          # 2 batches per epoch / accumulation 2
    assert after < before - 0.5, (before, after)


def _dpo_data(rng, n=4):
    out = []
    for _ in range(n):
        c, r = _seq(rng, 8), _seq(rng, 6)
        out.append({"chosen_ids": c["input_ids"], "chosen_labels": c["labels"],
                    "rejected_ids": r["input_ids"], "rejected_labels": r["labels"]})
    return out


def test_dpo_loss_is_log2_at_the_reference_and_training_raises_the_margin():
    rng = np.random.default_rng(11)
    data = _dpo_data(rng)
    model = _model(seed=12)
    apply_lora(model, rank=8)
    precompute_ref_logprobs(model, data)

    def margin():
        tot = 0.0
        for s in data:
            _, m = dpo_loss(model, s["chosen_ids"][None], s["chosen_labels"][None],
                            s["rejected_ids"][None], s["rejected_labels"][None],
                            s["ref_logprobs_chosen"][None], s["ref_logprobs_rejected"][None],
                            beta=0.5)
            tot += float(m["reward_margin"])
        return tot / len(data)

    s = data[0]
    loss0, _ = dpo_loss(model, s["chosen_ids"][None], s["chosen_labels"][None],
                        s["rejected_ids"][None], s["rejected_labels"][None],
                        s["ref_logprobs_chosen"][None], s["ref_logprobs_rejected"][None])
    assert abs(float(loss0) - math.log(2)) < 1e-4       # policy == reference
    assert abs(margin()) < 1e-4
    steps = _quiet(train_dpo, model, data,
                   cfg=DPOConfig(beta=0.5, lr=5e-3, warmup_steps=1, epochs=5, log_every=1000))
    assert steps == 20
    assert margin() > 0.05, margin()


def test_ppo_updates_policy_and_critic():
    rng = np.random.default_rng(13)
    prompts = [mx.array(rng.integers(0, VOCAB, 5).astype(np.int32)) for _ in range(2)]
    model = _model(seed=14)
    apply_lora(model, rank=4)
    value_head = ValueHead(64)
    mx.eval(value_head.parameters())

    def snapshot(module):
        return {k: mx.array(v) for k, v in mlx.utils.tree_flatten(module.trainable_parameters())}

    lora0, vh0 = snapshot(model), snapshot(value_head)
    mx.eval(lora0, vh0)
    cfg = PPOConfig(lr=1e-3, epochs_per_rollout=2, rollout_size=2, max_gen_len=6,
                    num_rollout_rounds=1, log_every=1000)
    mx.random.seed(15)
    steps = _quiet(train_ppo, model, value_head, prompts, cfg=cfg)
    assert steps == 4            # 2 samples x 2 epochs
    lora1, vh1 = snapshot(model), snapshot(value_head)
    assert any(float(mx.abs(lora1[k] - lora0[k]).max()) > 0 for k in lora0), "policy did not move"
    assert all(float(mx.abs(vh1[k] - vh0[k]).max()) > 0 for k in vh0), "critic did not move"
    assert all(bool(mx.all(mx.isfinite(v))) for v in list(lora1.values()) + list(vh1.values()))


# ── loader ──────────────────────────────────────────────────────────────────

def _write_hf_checkpoint(model: CausalLM, cfg: ModelConfig, d: Path):
    """Write `model` with Hugging Face key names + config.json into d."""
    weights = {}
    for k, v in mlx.utils.tree_flatten(model.parameters()):
        if k == "norm_weight":
            k = "norm.weight"
        k = k.replace("input_layernorm_weight", "input_layernorm.weight")
        k = k.replace("post_attention_layernorm_weight", "post_attention_layernorm.weight")
        weights["model." + k] = v
    mx.save_safetensors(str(d / "model.safetensors"), weights)
    fields = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "vocab_size",
              "max_position_embeddings", "rms_norm_eps", "rope_theta", "tie_word_embeddings")
    (d / "config.json").write_text(json.dumps({f: getattr(cfg, f) for f in fields}))


@contextlib.contextmanager
def _env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_load_model_round_trip_from_a_local_directory():
    cfg = _cfg(model_type="qwen2")          # qwen2: q/k/v projections carry a bias
    mx.random.seed(16)
    src = CausalLM(cfg)
    assert "bias" in src.layers[0].self_attn.q_proj
    mx.eval(src.parameters())
    ids = mx.array(np.random.default_rng(17).integers(0, VOCAB, (1, 7)).astype(np.int32))
    expected = src(ids)
    mx.eval(expected)
    with tempfile.TemporaryDirectory() as d:
        _write_hf_checkpoint(src, cfg, Path(d))
        loaded, loaded_cfg = load_model(d)
        assert loaded_cfg.attention_bias and loaded_cfg.head_dim == 16
        assert float(mx.abs(loaded(ids) - expected).max()) == 0.0
        q4, _ = load_model(d, bits=4)
        assert isinstance(q4.layers[0].mlp.gate_proj, nn.QuantizedLinear)
        assert isinstance(q4.embed_tokens, nn.Embedding)
        out = q4(ids)
        assert out.shape == expected.shape and bool(mx.all(mx.isfinite(out)))


def test_hub_cache_lookup_follows_the_hf_environment():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        with _env(HF_HUB_CACHE=str(d / "hubcache"), HF_HOME=str(d / "hfhome")):
            dirs = _hf_cache_dirs()
            assert dirs[0] == d / "hubcache" and dirs[1] == d / "hfhome" / "hub"
            assert dirs[2] == Path.home() / ".cache" / "huggingface" / "hub"
            snap = d / "hfhome" / "hub" / "models--acme--tiny" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            assert _resolve_model_path("acme/tiny") == snap
            # HF_HUB_CACHE wins once the repo is there too
            snap2 = d / "hubcache" / "models--acme--tiny" / "snapshots" / "def456"
            snap2.mkdir(parents=True)
            (snap2 / "config.json").write_text("{}")
            assert _resolve_model_path("acme/tiny") == snap2
        with _env(HF_HUB_CACHE=None, HF_HOME=None):
            assert _hf_cache_dirs() == [Path.home() / ".cache" / "huggingface" / "hub"]
            try:
                _resolve_model_path("acme/definitely-not-downloaded")
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("expected FileNotFoundError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
