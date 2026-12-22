"""Looped (weight-shared) transformer + per-loop LoRA on tiny random
models: no download, a few seconds."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest
from mlx import nn

from metalgrad.finetune.lora import (
    LoopLoRALinear,
    LoRALinear,
    apply_loop_lora,
    apply_lora,
    load_lora,
    merge_lora,
    save_lora,
    trainable_count,
)
from metalgrad.finetune.models import (
    CausalLM,
    LoopedCausalLM,
    ModelConfig,
    load_ouro,
    loopify,
)
from metalgrad.finetune.models.looped import _ouro_key
from metalgrad.finetune.sft import SFTConfig, default_loss, train_sft

VOCAB = 96


def _cfg(**kw) -> ModelConfig:
    base = dict(model_type="llama", hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                vocab_size=VOCAB, max_position_embeddings=256, rope_theta=10000.0,
                tie_word_embeddings=True)
    base.update(kw)
    return ModelConfig(**base)


def _lm(seed=0, **kw) -> CausalLM:
    mx.random.seed(seed)
    model = CausalLM(_cfg(**kw))
    # distinct norm weights per layer, so tying them would be visible
    for layer in model.layers:
        layer.input_layernorm_weight = 1.0 + 0.1 * mx.random.normal((64,))
        layer.post_attention_layernorm_weight = 1.0 + 0.1 * mx.random.normal((64,))
    mx.eval(model.parameters())
    return model


def _ids(seed=0, b=2, t=12):
    return mx.array(np.random.default_rng(seed).integers(0, VOCAB, (b, t)))


def _rel(a, b):
    a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def _randomise_adapters(model, seed=1, scale=0.05):
    mx.random.seed(seed)
    for _, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoopLoRALinear)):
            mod.lora_b = (mx.random.normal(mod.lora_b.shape) * scale).astype(mod.lora_b.dtype)


def _unroll(looped: LoopedCausalLM) -> CausalLM:
    """Independent reference: write every loop out as its own layer with
    the adapter merged into a private copy of the shared weight."""
    n, size = looped.n_loops, len(looped.loop)
    cfg = _cfg(num_hidden_layers=looped.effective_depth,
               tie_word_embeddings=looped.cfg.tie_word_embeddings)
    flat = CausalLM(cfg)
    flat.embed_tokens = looped.embed_tokens
    flat.norm_weight = looped.norm_weight
    flat.lm_head = looped.lm_head
    layers = list(looped.prelude)
    for j in range(n):
        for k in range(size):
            src = looped.loop[k]
            dst = flat.layers[len(looped.prelude) + j * size + k]
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                         "mlp.down_proj"):
                a, b = name.split(".")
                m = getattr(getattr(src, a), b)
                if isinstance(m, LoopLoRALinear):
                    w = m.base.weight + (m.lora_a[j] @ m.lora_b[j]).T * m.scale
                elif isinstance(m, LoRALinear):
                    w = m.base.weight + (m.lora_a @ m.lora_b).T * m.scale
                else:
                    w = m.weight
                getattr(getattr(dst, a), b).weight = w
            for key in ("input_layernorm_weight", "post_attention_layernorm_weight"):
                w = src[key]
                dst[key] = w[j] if w.ndim == 2 else w
            layers.append(dst)
    flat.layers = layers + list(looped.coda)
    return flat


# ── loopify ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("start,end,n_loops", [(1, 5, 2), (1, 5, 4), (0, 6, 3)])
def test_loopify_full_rank_is_exact(start, end, n_loops):
    model = _lm()
    ids = _ids()
    want = model(ids)
    looped = loopify(model, start=start, end=end, n_loops=n_loops, rank=64)
    assert len(looped.loop) == (end - start) // n_loops
    assert looped.effective_depth == 6
    assert _rel(looped(ids), want) < 1e-4


def test_loopify_error_falls_with_rank():
    ids = _ids()
    want = _lm()(ids)
    errs = [_rel(loopify(_lm(), start=1, end=5, n_loops=2, rank=r)(ids), want)
            for r in (2, 8, 32, 64)]
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[3] < 1e-4


def test_loopify_zero_init_is_the_mean_model():
    model = _lm()
    looped = loopify(model, start=1, end=5, n_loops=2, rank=4, init="zero")
    for _, mod in looped.named_modules():
        if isinstance(mod, LoopLoRALinear):
            assert float(mx.abs(mod.lora_b).max()) == 0.0
    q = looped.loop[0].self_attn.q_proj.base.weight
    mean = (model.layers[1].self_attn.q_proj.weight
            + model.layers[3].self_attn.q_proj.weight) / 2
    assert _rel(q, mean) < 1e-6
    # weights are shared: the looped model holds fewer parameters
    assert looped.num_params < model.num_params


def test_loopify_matches_unrolled_reference():
    looped = loopify(_lm(), start=1, end=5, n_loops=2, rank=8)
    _randomise_adapters(looped)
    ids = _ids(3)
    assert _rel(looped(ids), _unroll(looped)(ids)) < 1e-5


def test_loopify_averaged_norms_and_partial_targets():
    model = _lm()
    looped = loopify(model, start=0, end=4, n_loops=2, rank=4,
                     target_modules=("q_proj", "v_proj"), per_loop_norms=False)
    blk = looped.loop[0]
    assert blk.input_layernorm_weight.ndim == 1
    assert isinstance(blk.self_attn.q_proj, LoopLoRALinear)
    assert isinstance(blk.mlp.gate_proj, nn.Linear)
    ids = _ids()
    assert _rel(looped(ids), _unroll(looped)(ids)) < 1e-5


def test_loopify_rejects_bad_ranges():
    with pytest.raises(ValueError):
        loopify(_lm(), start=1, end=6, n_loops=2)       # 5 layers / 2 loops
    with pytest.raises(ValueError):
        loopify(_lm(), start=4, end=2, n_loops=1)
    with pytest.raises(ValueError):
        loopify(_lm(), start=0, end=4, n_loops=2, init="random")


def test_only_adapters_train_and_every_loop_gets_gradient():
    looped = loopify(_lm(), start=1, end=5, n_loops=2, rank=4)
    names = [n for n, _ in mlx.utils.tree_flatten(looped.trainable_parameters())]
    assert names and all("lora_a" in n or "lora_b" in n for n in names)
    ids = _ids()
    batch = {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}
    _, grads = nn.value_and_grad(looped, lambda b: default_loss(looped, b))(batch)
    for name, g in mlx.utils.tree_flatten(grads):
        per_loop = mx.abs(g).reshape(g.shape[0], -1).max(axis=1)
        assert float(per_loop.min()) > 0, name


def test_per_loop_adapter_changes_only_its_loop():
    looped = loopify(_lm(), start=1, end=5, n_loops=2, rank=4, init="zero")
    ids = _ids()
    one_loop = looped(ids, n_loops=1)
    q = looped.loop[0].self_attn.q_proj
    b = np.zeros(q.lora_b.shape, dtype=np.float32)
    b[1] = 0.1                                   # touch loop 1 only
    q.lora_b = mx.array(b)
    assert _rel(looped(ids, n_loops=1), one_loop) < 1e-6
    assert _rel(looped(ids), _unroll(looped)(ids)) < 1e-5


def test_gradient_checkpointing_same_gradients():
    looped = loopify(_lm(), start=1, end=5, n_loops=2, rank=4)
    _randomise_adapters(looped)
    ids = _ids()
    batch = {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}
    fn = nn.value_and_grad(looped, lambda b: default_loss(looped, b))
    l0, g0 = fn(batch)
    looped.gradient_checkpointing = True
    l1, g1 = fn(batch)
    assert abs(float(l0) - float(l1)) < 1e-6
    for (n0, a), (_, b) in zip(mlx.utils.tree_flatten(g0), mlx.utils.tree_flatten(g1)):
        assert _rel(a, b) < 1e-4, n0


# ── adapters on a native looped model ────────────────────────────────────────

def _native(seed=0, **kw) -> LoopedCausalLM:
    mx.random.seed(seed)
    model = LoopedCausalLM(_cfg(sandwich_norm=True, tie_word_embeddings=False),
                           n_loop_layers=2, n_loops=3, norm_each_loop=True,
                           exit_gate=True, **kw)
    mx.eval(model.parameters())
    return model


def test_shared_and_per_loop_lora_on_native_model():
    model = _native()
    ids = _ids()
    base = model(ids)
    n = apply_loop_lora(model, model.loop, model.n_loops, rank=4)
    assert n == sum(m.lora_a.size + m.lora_b.size
                    for _, m in model.named_modules() if isinstance(m, LoopLoRALinear))
    assert _rel(model(ids), base) < 1e-6          # lora_b = 0
    trainable, total = trainable_count(model)
    assert trainable == n and total > n

    shared = _native()
    apply_lora(shared, rank=4)
    t_shared, _ = trainable_count(shared)
    assert trainable == 3 * t_shared              # one adapter per loop


def test_merge_refuses_per_loop_adapters():
    model = _native()
    apply_loop_lora(model, model.loop, model.n_loops, rank=2)
    with pytest.raises(ValueError, match="per-loop"):
        merge_lora(model)


def test_save_load_per_loop_adapters():
    model = _native()
    apply_loop_lora(model, model.loop, model.n_loops, rank=2)
    _randomise_adapters(model)
    ids = _ids()
    want = model(ids)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sub" / "loop.npz"
        save_lora(model, path)
        other = _native()
        apply_loop_lora(other, other.loop, other.n_loops, rank=2)
        load_lora(other, path)
        assert _rel(other(ids), want) < 1e-6


# ── Ouro-style model ─────────────────────────────────────────────────────────

def test_exit_distribution_and_expected_logits():
    model = _native()
    ids = _ids()
    states = model.loop_states(ids)
    assert len(states) == 3
    pdf = model.exit_distribution(states)
    assert pdf.shape == (2, 12, 3)
    assert _rel(pdf.sum(axis=-1), mx.ones((2, 12))) < 1e-5
    want = sum(model.logits_from_hidden(h) * pdf[..., i:i + 1]
               for i, h in enumerate(states))
    assert _rel(model(ids, exit="expected"), want) < 1e-5
    assert _rel(model(ids), model.logits_from_hidden(states[-1])) < 1e-6
    assert _rel(model(ids, n_loops=2), model.logits_from_hidden(states[1])) < 1e-6
    with pytest.raises(ValueError):
        model(ids, exit="first")


def test_norm_variants_are_scale_invariant_where_they_should_be():
    ids = _ids()
    # sandwich norm: the norm after attention removes any scale of o_proj
    mx.random.seed(0)
    m = CausalLM(_cfg(sandwich_norm=True, num_hidden_layers=1))
    want = m(ids)
    m.layers[0].self_attn.o_proj.weight = m.layers[0].self_attn.o_proj.weight * 3.0
    assert _rel(m(ids), want) < 2e-3
    # qk norm: q is normalised over the head dim, so scaling q_proj is a no-op
    mx.random.seed(0)
    m = CausalLM(_cfg(qk_norm=True, num_hidden_layers=1))
    want = m(ids)
    m.layers[0].self_attn.q_proj.weight = m.layers[0].self_attn.q_proj.weight * 3.0
    assert _rel(m(ids), want) < 2e-3
    # and neither holds for the plain block
    mx.random.seed(0)
    m = CausalLM(_cfg(num_hidden_layers=1))
    want = m(ids)
    m.layers[0].self_attn.q_proj.weight = m.layers[0].self_attn.q_proj.weight * 3.0
    assert _rel(m(ids), want) > 2e-2


def _write_ouro(d: Path, model: LoopedCausalLM, drop: str | None = None):
    hf = {}
    for name, value in mlx.utils.tree_flatten(model.parameters()):
        if name == "lm_head.weight":
            key = name
        elif name == "norm_weight":
            key = "model.norm.weight"
        elif name.startswith("loop."):
            key = "model.layers." + name[len("loop."):]
            if key.endswith("_weight"):
                key = key[: -len("_weight")] + ".weight"
        else:
            key = "model." + name
        assert _ouro_key(key) == name
        hf[key] = value
    if drop:
        del hf[drop]
    mx.save_safetensors(str(d / "model.safetensors"), hf)
    cfg = model.cfg
    (d / "config.json").write_text(json.dumps(dict(
        model_type="ouro", hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size, num_hidden_layers=2,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
        vocab_size=cfg.vocab_size, rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta, tie_word_embeddings=False,
        total_ut_steps=3, layer_types=["full_attention"] * 2)))


def test_load_ouro_round_trip_and_strict_coverage():
    model = _native()
    for blk in model.loop:                       # non-trivial norm weights
        for key in ("input_layernorm_2_weight", "post_attention_layernorm_2_weight"):
            blk[key] = 1.0 + 0.1 * mx.random.normal((64,))
    ids = _ids()
    want = model(ids, exit="expected")
    with tempfile.TemporaryDirectory() as d:
        _write_ouro(Path(d), model)
        loaded, cfg = load_ouro(d)
        assert cfg.sandwich_norm and loaded.n_loops == 3
        assert _rel(loaded(ids, exit="expected"), want) < 1e-6
    with tempfile.TemporaryDirectory() as d:
        _write_ouro(Path(d), model, drop="model.layers.1.input_layernorm_2.weight")
        with pytest.raises(ValueError, match="missing"):
            load_ouro(d)


# ── training ─────────────────────────────────────────────────────────────────

def _data(n=16, t=17, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        start = int(rng.integers(0, VOCAB))
        seq = (start + np.arange(t)) % VOCAB       # learnable: next = cur + 1
        out.append({"input_ids": mx.array(seq[:-1]), "labels": mx.array(seq[1:])})
    return out


@pytest.mark.parametrize("kind", ["loopified", "native"])
def test_sft_reduces_loss_and_saves_final_adapters(kind):
    if kind == "loopified":
        model = loopify(_lm(), start=1, end=5, n_loops=2, rank=4)
    else:
        model = _native()
        apply_loop_lora(model, model.loop, model.n_loops, rank=4)
    data = _data()
    batch = {"input_ids": mx.stack([d["input_ids"] for d in data]),
             "labels": mx.stack([d["labels"] for d in data])}
    before = float(default_loss(model, batch))
    cfg = SFTConfig(lr=5e-3, warmup_steps=2, epochs=6, batch_size=4,
                    log_every=1000, gradient_checkpointing=(kind == "native"))
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        path = Path(d) / "out" / "adapters.npz"
        steps = train_sft(model, data, cfg=cfg, save_path=str(path))
        assert steps == 24
        assert path.exists()                     # no val data: final save
        saved = mx.load(str(path))
    assert saved and all("lora_" in k for k in saved)
    after = float(default_loss(model, batch))
    assert after < before * 0.9, (before, after)


# ── quantized base ───────────────────────────────────────────────────────────

def test_per_loop_adapters_on_a_quantized_base():
    from metalgrad.finetune.models.loader import _quantize_safe

    ids = _ids()
    # loopify first, then quantize what is left frozen
    looped = loopify(_lm(), start=1, end=5, n_loops=2, rank=8)
    want = looped(ids)
    _quantize_safe(looped, group_size=32, bits=8)
    q = looped.loop[0].self_attn.q_proj
    assert isinstance(q, LoopLoRALinear) and isinstance(q.base, nn.QuantizedLinear)
    assert _rel(looped(ids), want) < 0.1
    names = [n for n, _ in mlx.utils.tree_flatten(looped.trainable_parameters())]
    assert names and all("lora_" in n for n in names)

    # a quantized native model takes adapters of the right shape
    model = _native()
    _quantize_safe(model, group_size=32, bits=4)
    apply_loop_lora(model, model.loop, model.n_loops, rank=4)
    g = model.loop[0].mlp.gate_proj
    assert g.lora_a.shape == (3, 64, 4) and g.lora_b.shape == (3, 4, 128)
    batch = {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}
    loss, grads = nn.value_and_grad(model, lambda b: default_loss(model, b))(batch)
    assert np.isfinite(float(loss))
    assert all(np.isfinite(np.array(g)).all() for _, g in mlx.utils.tree_flatten(grads))
