"""Qwen3-TTS talker on a tiny random model: layout, alignment, causality,
checkpoint round trip, LoRA training and export. No download."""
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

from metalgrad.finetune.data import IGNORE_INDEX
from metalgrad.finetune.lora import apply_lora, merge_lora
from metalgrad.finetune.models.qwen3_tts import (
    Qwen3TTSConfig,
    Qwen3TTSTalker,
    _hf_key,
    _our_key,
    collate,
    encode_text,
    export_checkpoint,
    layout,
    load_qwen3_tts,
    load_tts_jsonl,
    tts_batches,
    tts_loss,
)
from metalgrad.finetune.sft import SFTConfig, train_sft

G, CODEBOOK = 4, 16
PAD, BOS, EOS, THINK, NOTHINK, TBOS, TEOS, ENGLISH = 40, 41, 42, 43, 44, 45, 46, 47
TTS_PAD, TTS_BOS, TTS_EOS = 60, 61, 62


def _block(hidden, layers, vocab):
    return dict(hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=vocab,
                rms_norm_eps=1e-6, rope_theta=10000.0)


def _config_dict(predictor_hidden=32) -> dict:
    talker = _block(32, 2, 48)
    talker.update(
        code_predictor_config=dict(_block(predictor_hidden, 2, CODEBOOK), num_code_groups=G),
        text_vocab_size=64, text_hidden_size=24, num_code_groups=G,
        codec_pad_id=PAD, codec_bos_id=BOS, codec_eos_token_id=EOS, codec_think_id=THINK,
        codec_nothink_id=NOTHINK, codec_think_bos_id=TBOS, codec_think_eos_id=TEOS,
        codec_language_id={"english": ENGLISH}, spk_id={}, spk_is_dialect={})
    return dict(model_type="qwen3_tts", tokenizer_type="qwen3_tts_tokenizer_12hz",
                tts_model_type="base", tts_pad_token_id=TTS_PAD, tts_bos_token_id=TTS_BOS,
                tts_eos_token_id=TTS_EOS, talker_config=talker)


def _model(seed=0, **kw):
    mx.random.seed(seed)
    cfg = Qwen3TTSConfig.from_dict(_config_dict(**kw))
    model = Qwen3TTSTalker(cfg)
    model.speaker_embedding = mx.random.normal((32,)) * 0.1
    mx.eval(model.parameters())
    return model, cfg


def _item(seed=0, n_text=5, n_frames=6, spk=True, language="auto"):
    rng = np.random.default_rng(seed)
    item = {"text_ids": [1, 2, 3] + rng.integers(4, 50, n_text).tolist(),
            "codes": rng.integers(0, CODEBOOK, (n_frames, G)).astype(np.int32),
            "language": language}
    if spk:
        item["spk_emb"] = rng.standard_normal(32).astype(np.float32)
    return item


def _rel(a, b):
    a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


# ── layout ───────────────────────────────────────────────────────────────────

def test_layout_rows_match_the_inference_prompt():
    _, cfg = _model()
    item = _item(n_text=2, n_frames=3)
    c0 = item["codes"][:, 0].tolist()
    r = layout(cfg, item, use_speaker=True)
    t1, t2 = item["text_ids"][3:]
    assert r["text_ids"].tolist() == [1, 2, 3, TTS_PAD, TTS_PAD, TTS_PAD, TTS_PAD, TTS_BOS,
                                      t1, t2, TTS_EOS, TTS_PAD] + [TTS_PAD] * 4
    assert r["codec_ids"].tolist() == [0, 0, 0, NOTHINK, TBOS, TEOS, 0, PAD,
                                       PAD, PAD, PAD, BOS] + c0 + [EOS]
    assert r["codec_mask"].tolist() == [False] * 3 + [True] * 3 + [False] + [True] * 9
    assert r["speaker_mask"].tolist() == [False] * 6 + [True] + [False] * 9
    assert r["frame_mask"].tolist() == [False] * 12 + [True] * 3 + [False]
    assert (r["codes"][12:15] == item["codes"]).all() and not r["codes"][:12].any()
    # row p is trained to predict the codec token of row p + 1
    want = [IGNORE_INDEX] * 11 + c0 + [EOS, IGNORE_INDEX]
    assert r["labels"].tolist() == want
    live = r["labels"] != IGNORE_INDEX
    assert (r["labels"][:-1][live[:-1]] == r["codec_ids"][1:][live[:-1]]).all()


def test_layout_language_and_no_speaker():
    _, cfg = _model()
    item = _item(n_text=2, n_frames=3, language="English")
    r = layout(cfg, item, use_speaker=False)
    assert r["codec_ids"][3:8].tolist() == [THINK, TBOS, ENGLISH, TEOS, PAD]
    assert not r["speaker_mask"].any()
    assert r["text_ids"][3:8].tolist() == [TTS_PAD] * 4 + [TTS_BOS]
    with pytest.raises(ValueError, match="language"):
        layout(cfg, dict(item, language="klingon"), True)
    with pytest.raises(ValueError, match="audio_codes"):
        layout(cfg, dict(item, codes=np.zeros((3, G + 1), np.int32)), True)


def test_collate_pads_and_indexes_frames():
    _, cfg = _model()
    items = [_item(0, n_text=3, n_frames=4), _item(1, n_text=6, n_frames=7)]
    b = collate(cfg, items)
    t = b["labels"].shape[1]
    assert b["codes"].shape == (2, t, G) and b["spk_emb"].shape == (2, 32)
    short = len(layout(cfg, items[0], True)["labels"])
    assert (np.array(b["labels"])[0, short:] == IGNORE_INDEX).all()
    assert not np.array(b["text_mask"])[0, short:].any()
    idx = np.array(b["frame_index"])
    assert len(idx) == 11
    assert np.array(b["frame_mask"]).reshape(-1)[idx].all()
    # without a speaker x-vector on every item the batch carries none
    assert "spk_emb" not in collate(cfg, [items[0], _item(2, spk=False)])


def test_encode_text_and_jsonl():
    class Tok:
        def __call__(self, s):
            assert s.startswith("<|im_start|>assistant\n") and s.endswith("assistant\n")
            body = s[len("<|im_start|>assistant\n"):s.index("<|im_end|>")]
            return {"input_ids": [1, 2, 3] + [ord(c) % 50 for c in body] + [9] * 5}
    assert encode_text(Tok(), "hi") == [1, 2, 3, ord("h") % 50, ord("i") % 50]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.jsonl"
        rows = [{"text": "ab", "audio_codes": np.zeros((9, G), int).tolist(), "spk_emb": [0.0] * 32},
                {"text": "cd", "audio_codes": np.ones((5, G), int).tolist(), "language": "English"}]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        data = load_tts_jsonl(str(p), Tok(), max_frames=6)
    assert [len(d["codes"]) for d in data] == [6, 5]
    assert "spk_emb" in data[0] and "spk_emb" not in data[1]
    assert data[1]["language"] == "English"


# ── model ────────────────────────────────────────────────────────────────────

def test_losses_are_near_chance_for_a_random_model():
    model, cfg = _model()
    main, sub = model.losses(collate(cfg, [_item(0), _item(1)]))
    assert abs(float(main) - np.log(48)) < 1.0
    assert abs(float(sub) - np.log(CODEBOOK)) < 1.0
    assert abs(float(tts_loss(model, collate(cfg, [_item(0), _item(1)]), 0.3))
               - (float(main) + 0.3 * float(sub))) < 1e-5


def test_talker_is_causal_and_uses_every_input_channel():
    model, cfg = _model()
    item = _item(0, n_frames=6)
    b = collate(cfg, [item])
    base = model.codec_head(model.hidden_states(b))
    first = int(np.flatnonzero(np.array(b["frame_mask"])[0])[0])

    def changed(**kw):
        other = dict(item, **kw)
        return model.codec_head(model.hidden_states(collate(cfg, [other])))

    codes = item["codes"].copy()
    codes[4, 2] = (codes[4, 2] + 1) % CODEBOOK          # a later codebook of frame 4
    out = changed(codes=codes)
    assert _rel(out[:, :first + 4], base[:, :first + 4]) < 1e-5     # the past is untouched
    assert _rel(out[:, first + 4:], base[:, first + 4:]) > 1e-4     # frame 4 onward moves
    text = list(item["text_ids"]); text[4] = (text[4] + 1) % 50
    assert _rel(changed(text_ids=text)[:, first:], base[:, first:]) > 1e-4
    spk = item["spk_emb"] + 1.0
    assert _rel(changed(spk_emb=spk)[:, first:], base[:, first:]) > 1e-4
    assert _rel(changed(spk_emb=spk)[:, :6], base[:, :6]) < 1e-5    # rows before the speaker


@pytest.mark.parametrize("predictor_hidden", [32, 16])
def test_code_predictor_sees_only_earlier_codebooks(predictor_hidden):
    model, _ = _model(predictor_hidden=predictor_hidden)
    cp = model.code_predictor
    assert (cp.small_to_mtp_projection is None) == (predictor_hidden == 32)
    rng = np.random.default_rng(0)
    hidden = mx.array(rng.standard_normal((5, 32)).astype(np.float32))
    codes = rng.integers(0, CODEBOOK, (5, G)).astype(np.int32)

    def run(c):
        c = mx.array(c)
        return cp.logits(hidden, c, model.codec_embedding(c[:, 0]))

    base = run(codes)
    assert base.shape == (5, G - 1, CODEBOOK)
    for j in range(G):
        c = codes.copy(); c[:, j] = (c[:, j] + 1) % CODEBOOK
        out = run(c)
        for i in range(1, G):                    # logits for codebook i
            moved = _rel(out[:, i - 1], base[:, i - 1]) > 1e-5
            assert moved == (j < i), (j, i)
    assert _rel(cp.logits(hidden + 1.0, mx.array(codes), model.codec_embedding(mx.array(codes[:, 0]))),
                base) > 1e-4


def test_code_predictor_conditions_on_the_state_before_the_frame():
    """`losses` must feed row p-1 (the state that predicted the frame's
    first code), not the frame's own row."""
    model, cfg = _model()
    b = collate(cfg, [_item(0), _item(1)])
    h = model.hidden_states(b)
    bsz, t, width = h.shape
    flat = b["frame_index"]
    codes = b["codes"].reshape(bsz * t, -1)[flat]
    from metalgrad.ops import cross_entropy
    want = cross_entropy(model.code_predictor.logits(
        h.reshape(bsz * t, width)[flat - 1], codes, model.codec_embedding(codes[:, 0])),
        codes[:, 1:])
    assert abs(float(model.losses(b)[1]) - float(want)) < 1e-6


# ── checkpoint ───────────────────────────────────────────────────────────────

def _write_checkpoint(d: Path, model, drop=None):
    state = {}
    for name, value in mlx.utils.tree_flatten(model.parameters()):
        if name == "speaker_embedding":
            continue
        hf = _hf_key(name)
        assert _our_key(hf) == name, (name, hf)
        state[hf] = value
    state["speaker_encoder.fc.weight"] = mx.ones((3, 3))
    if drop:
        del state[drop]
    mx.save_safetensors(str(d / "model.safetensors"), state)
    (d / "config.json").write_text(json.dumps(_config_dict()))
    (d / "speech_tokenizer").mkdir()
    (d / "speech_tokenizer" / "config.json").write_text("{}")


def test_key_names_follow_the_upstream_state_dict():
    assert _our_key("talker.model.layers.3.self_attn.q_norm.weight") == "layers.3.self_attn.q_norm_weight"
    assert _our_key("talker.model.norm.weight") == "norm_weight"
    assert _our_key("talker.code_predictor.model.norm.weight") == "code_predictor.norm_weight"
    assert _our_key("talker.code_predictor.model.codec_embedding.7.weight") == "code_predictor.codec_embedding.7.weight"
    assert _our_key("talker.code_predictor.lm_head.2.weight") == "code_predictor.lm_head.2.weight"
    assert _our_key("talker.code_predictor.small_to_mtp_projection.bias") == "code_predictor.small_to_mtp_projection.bias"
    assert _our_key("talker.text_projection.linear_fc1.bias") == "text_projection.linear_fc1.bias"
    assert _our_key("talker.model.text_embedding.weight") == "text_embedding.weight"
    assert _our_key("speaker_encoder.blocks.0.conv.weight") is None


def test_load_round_trip_and_strict_coverage():
    model, cfg = _model()
    b = collate(cfg, [_item(0), _item(1)])
    want = model.losses(b)
    with tempfile.TemporaryDirectory() as d:
        _write_checkpoint(Path(d), model)
        loaded, _ = load_qwen3_tts(d)
        assert float(mx.abs(loaded.speaker_embedding).max()) == 0.0
        got = loaded.losses(b)                    # batch carries its own spk_emb
        assert abs(float(got[0]) - float(want[0])) < 1e-6
        assert abs(float(got[1]) - float(want[1])) < 1e-6
    with tempfile.TemporaryDirectory() as d:
        _write_checkpoint(Path(d), model, drop="talker.model.layers.1.self_attn.k_norm.weight")
        with pytest.raises(ValueError, match="missing"):
            load_qwen3_tts(d)


def test_train_merge_export_reload():
    model, cfg = _model()
    data = [_item(i, n_text=4, n_frames=5, spk=False) for i in range(8)]
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        src = Path(d) / "src"; src.mkdir()
        _write_checkpoint(src, model)
        model, cfg = load_qwen3_tts(str(src))
        model.speaker_embedding = mx.full((32,), 0.05)
        apply_lora(model, rank=4)
        model.unfreeze(keys=["speaker_embedding"], recurse=False)
        names = [n for n, _ in mlx.utils.tree_flatten(model.trainable_parameters())]
        assert "speaker_embedding" in names
        assert any(n.startswith("code_predictor.layers") and "lora_a" in n for n in names)
        assert any(n.startswith("layers.") and "lora_b" in n for n in names)

        batch_fn = tts_batches(cfg, 4)
        probe = collate(cfg, data)
        before = float(tts_loss(model, probe))
        steps = train_sft(model, data, cfg=SFTConfig(lr=1e-2, warmup_steps=2, epochs=10,
                                                     batch_size=4, log_every=1000),
                          save_path=str(Path(d) / "lora.npz"), loss_fn=tts_loss,
                          batch_fn=batch_fn)
        after = float(tts_loss(model, probe))
        assert steps == 20 and after < before * 0.9, (before, after)
        assert float(mx.abs(model.speaker_embedding - 0.05).max()) > 0   # it trained

        with pytest.raises(ValueError, match="merge"):
            export_checkpoint(model, str(src), Path(d) / "bad")
        merge_lora(model)
        merged = float(tts_loss(model, probe))
        assert abs(merged - after) < 1e-4

        out = export_checkpoint(model, str(src), Path(d) / "voice", speaker_name="demo",
                                speaker_id=30)
        config = json.loads((out / "config.json").read_text())
        assert config["tts_model_type"] == "custom_voice"
        assert config["talker_config"]["spk_id"] == {"demo": 30}
        assert (out / "speech_tokenizer" / "config.json").exists()
        state = mx.load(str(out / "model.safetensors"))
        assert not any(k.startswith("speaker_encoder.") for k in state)
        row = state["talker.model.codec_embedding.weight"][30]
        assert _rel(row, model.speaker_embedding) < 1e-6
        assert _rel(state["talker.model.codec_embedding.weight"][29],
                    model.codec_embedding.weight[29]) < 1e-6

        # the exported directory is a loadable checkpoint with the same losses,
        # once the voice is read back from its codec-embedding row
        again, _ = load_qwen3_tts(str(out))
        again.speaker_embedding = again.codec_embedding.weight[30]
        again.codec_embedding.weight = model.codec_embedding.weight
        assert abs(float(tts_loss(again, probe)) - merged) < 1e-5

        base = export_checkpoint(model, str(src), Path(d) / "base")
        assert "speaker_encoder.fc.weight" in mx.load(str(base / "model.safetensors"))
