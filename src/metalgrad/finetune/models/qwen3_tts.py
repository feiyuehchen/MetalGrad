"""Qwen3-TTS (12 Hz, 2026) talker for LoRA fine-tuning.

A codec-token TTS language model: a decoder-only *talker* reads text and
predicts the first codebook of each audio frame; a small *code predictor*
then predicts the remaining codebooks of that frame from the talker's
hidden state. Both are stacks of the generic block with QK-norm.

What is here: the two transformers, the embeddings and heads, the
training layout, the loss, and export back to the upstream checkpoint
format. What is not: the speech tokenizer (audio <-> codes) and the
speaker encoder. Audio codes and speaker embeddings are computed once
with the upstream ``qwen-tts`` package (``scripts/prepare_qwen3_tts_data.py``)
and synthesis from a fine-tuned model also runs there, on the exported
checkpoint.

The training layout follows the model's own non-streaming inference
prompt (``Qwen3TTSForConditionalGeneration.generate``), one position per
row, text channel + codec channel summed::

    <|im_start|> assistant \\n          | -
    tts_pad ...                        | nothink think_bos think_eos   (or think think_bos <lang> think_eos)
    tts_pad                            | <speaker embedding>           (optional)
    tts_bos                            | codec_pad
    text tokens ..., tts_eos           | codec_pad ...
    tts_pad                            | codec_bos
    tts_pad (one row per audio frame)  | sum of the frame's 16 code embeddings
    tts_pad                            | codec_eos

Position p predicts the first-codebook token of position p + 1, and the
hidden state that predicts frame k's first code is also the one the code
predictor conditions on for the rest of frame k.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.utils
import numpy as np
from mlx import nn

from metalgrad.finetune.data import IGNORE_INDEX
from metalgrad.ops import cross_entropy, rms_norm

from .config import ModelConfig
from .looped import check_coverage
from .transformer import TransformerBlock, causal_mask, run_blocks

ROLE_TOKENS = 3          # <|im_start|> assistant \n
TEMPLATE = "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
TEMPLATE_TAIL = 5        # tokens of "<|im_end|>\n<|im_start|>assistant\n"


def _block_config(d: dict) -> ModelConfig:
    return ModelConfig(
        model_type="qwen3_tts", hidden_size=d["hidden_size"],
        intermediate_size=d["intermediate_size"],
        num_hidden_layers=d["num_hidden_layers"],
        num_attention_heads=d["num_attention_heads"],
        num_key_value_heads=d["num_key_value_heads"],
        head_dim=d.get("head_dim"), vocab_size=d["vocab_size"],
        max_position_embeddings=d.get("max_position_embeddings", 32768),
        rms_norm_eps=d.get("rms_norm_eps", 1e-6),
        rope_theta=float(d.get("rope_theta", 1e6)),
        tie_word_embeddings=False, attention_bias=bool(d.get("attention_bias", False)),
        # the talker's 3-axis rotary positions are all equal for a
        # text + audio sequence, which is ordinary 1-D RoPE
        rope_scaling=None, qk_norm=True,
    )


@dataclass
class Qwen3TTSConfig:
    talker: ModelConfig
    predictor: ModelConfig
    text_vocab_size: int
    text_hidden_size: int
    num_code_groups: int
    tts_pad_token_id: int
    tts_bos_token_id: int
    tts_eos_token_id: int
    codec_pad_id: int
    codec_bos_id: int
    codec_eos_token_id: int
    codec_think_id: int
    codec_nothink_id: int
    codec_think_bos_id: int
    codec_think_eos_id: int
    codec_language_id: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> Qwen3TTSConfig:
        t = d["talker_config"]
        if d.get("tokenizer_type", "qwen3_tts_tokenizer_12hz") != "qwen3_tts_tokenizer_12hz":
            raise NotImplementedError(f"tokenizer_type {d['tokenizer_type']!r}")
        return cls(
            talker=_block_config(t), predictor=_block_config(t["code_predictor_config"]),
            text_vocab_size=t["text_vocab_size"], text_hidden_size=t["text_hidden_size"],
            num_code_groups=t["num_code_groups"],
            tts_pad_token_id=d["tts_pad_token_id"], tts_bos_token_id=d["tts_bos_token_id"],
            tts_eos_token_id=d["tts_eos_token_id"],
            codec_pad_id=t["codec_pad_id"], codec_bos_id=t["codec_bos_id"],
            codec_eos_token_id=t["codec_eos_token_id"], codec_think_id=t["codec_think_id"],
            codec_nothink_id=t["codec_nothink_id"],
            codec_think_bos_id=t["codec_think_bos_id"],
            codec_think_eos_id=t["codec_think_eos_id"],
            codec_language_id=dict(t.get("codec_language_id", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Qwen3TTSConfig:
        with open(path) as f:
            return cls.from_dict(json.load(f))


class _ResizeMLP(nn.Module):
    def __init__(self, d_in: int, d_mid: int, d_out: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(d_in, d_mid, bias=True)
        self.linear_fc2 = nn.Linear(d_mid, d_out, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.silu(self.linear_fc1(x)))


class CodePredictor(nn.Module):
    """Predicts codebooks 1..G-1 of one frame from the talker state."""

    def __init__(self, cfg: ModelConfig, talker_hidden: int, num_code_groups: int):
        super().__init__()
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm_weight = mx.ones(cfg.hidden_size)
        self._eps = cfg.rms_norm_eps
        n = num_code_groups - 1
        # input embeddings live in the talker's width
        self.codec_embedding = [nn.Embedding(cfg.vocab_size, talker_hidden) for _ in range(n)]
        self.lm_head = [nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) for _ in range(n)]
        self.small_to_mtp_projection = None if cfg.hidden_size == talker_hidden else \
            nn.Linear(talker_hidden, cfg.hidden_size, bias=True)

    def logits(self, hidden: mx.array, codes: mx.array, code0_embed: mx.array,
               checkpoint: bool = False) -> mx.array:
        """hidden (N, H): talker state that predicted each frame's first
        code; codes (N, G); code0_embed (N, H): talker embedding of the
        first code. Returns logits (N, G-1, V) for codebooks 1..G-1."""
        g = codes.shape[1]
        seq = [hidden[:, None, :], code0_embed[:, None, :]]
        seq += [self.codec_embedding[i - 1](codes[:, i:i + 1]) for i in range(1, g - 1)]
        x = mx.concatenate(seq, axis=1)                       # (N, G, H)
        if self.small_to_mtp_projection is not None:
            x = self.small_to_mtp_projection(x)
        x = run_blocks(self.layers, x, causal_mask(x), 0, checkpoint)
        x = rms_norm(x, self.norm_weight, self._eps)
        return mx.stack([self.lm_head[i - 1](x[:, i]) for i in range(1, g)], axis=1)


class Qwen3TTSTalker(nn.Module):
    def __init__(self, cfg: Qwen3TTSConfig):
        super().__init__()
        self.cfg = cfg
        t = cfg.talker
        self.text_embedding = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.codec_embedding = nn.Embedding(t.vocab_size, t.hidden_size)
        self.text_projection = _ResizeMLP(cfg.text_hidden_size, cfg.text_hidden_size, t.hidden_size)
        self.layers = [TransformerBlock(t) for _ in range(t.num_hidden_layers)]
        self.norm_weight = mx.ones(t.hidden_size)
        self._eps = t.rms_norm_eps
        self.codec_head = nn.Linear(t.hidden_size, t.vocab_size, bias=False)
        self.code_predictor = CodePredictor(cfg.predictor, t.hidden_size, cfg.num_code_groups)
        # used at the speaker row when a batch brings no `spk_emb`;
        # frozen at zero unless the caller unfreezes it to learn a voice
        self.speaker_embedding = mx.zeros(t.hidden_size)
        self.gradient_checkpointing = False

    # ── forward ──────────────────────────────────────────────────────────

    def input_embeddings(self, batch: dict) -> mx.array:
        """(B, T, H) input rows: projected text + codec + frame codes + speaker."""
        dtype = self.codec_embedding.weight.dtype
        text = self.text_projection(self.text_embedding(batch["text_ids"]))
        x = text * batch["text_mask"][..., None].astype(dtype)
        x = x + self.codec_embedding(batch["codec_ids"]) * batch["codec_mask"][..., None].astype(dtype)

        frame = batch["frame_mask"][..., None].astype(dtype)
        codes = batch["codes"]
        extra = None
        for i in range(1, codes.shape[-1]):
            e = self.code_predictor.codec_embedding[i - 1](codes[..., i])
            extra = e if extra is None else extra + e
        x = x + extra * frame

        spk_mask = batch["speaker_mask"][..., None].astype(dtype)
        spk = batch.get("spk_emb")
        spk = self.speaker_embedding[None, None, :] if spk is None else spk[:, None, :]
        return x + spk.astype(dtype) * spk_mask

    def hidden_states(self, batch: dict) -> mx.array:
        x = self.input_embeddings(batch)
        x = run_blocks(self.layers, x, causal_mask(x), 0, self.gradient_checkpointing)
        return rms_norm(x, self.norm_weight, self._eps)

    def losses(self, batch: dict) -> tuple[mx.array, mx.array]:
        """(first-codebook loss, code-predictor loss), each a mean over
        its own targets."""
        h = self.hidden_states(batch)
        main = cross_entropy(self.codec_head(h), batch["labels"], ignore_index=IGNORE_INDEX)

        b, t, width = h.shape
        flat = batch["frame_index"]                       # (N,) = b*T + p of each frame row
        codes = batch["codes"].reshape(b * t, -1)[flat]   # (N, G)
        # frame k sits at row p; the state that predicted its first code is row p-1
        hidden = h.reshape(b * t, width)[flat - 1]
        logits = self.code_predictor.logits(
            hidden, codes, self.codec_embedding(codes[:, 0]), self.gradient_checkpointing)
        sub = cross_entropy(logits, codes[:, 1:])
        return main, sub

    @property
    def num_params(self) -> int:
        return sum(p.size for _, p in mlx.utils.tree_flatten(self.parameters()))


def tts_loss(model: Qwen3TTSTalker, batch: dict, sub_weight: float = 0.3) -> mx.array:
    """First-codebook loss + ``sub_weight`` x code-predictor loss (0.3 is
    the weight of the upstream fine-tuning script)."""
    main, sub = model.losses(batch)
    return main + sub_weight * sub


# ── data ─────────────────────────────────────────────────────────────────────

def encode_text(tokenizer, text: str) -> list[int]:
    """Token ids of the role prefix + the text, as the upstream processor
    produces them (template tail removed)."""
    ids = tokenizer(TEMPLATE.format(text=text))["input_ids"]
    return list(ids[:-TEMPLATE_TAIL])


def load_tts_jsonl(path: str, tokenizer, max_samples: int | None = None,
                   max_frames: int | None = None) -> list[dict]:
    """Read the upstream fine-tuning format, one JSON object per line:
    ``text``, ``audio_codes`` (frames x 16), optional ``language`` and
    ``spk_emb`` (speaker x-vector, talker width)."""
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            codes = np.asarray(row["audio_codes"], dtype=np.int32)
            if max_frames:
                codes = codes[:max_frames]
            item = {"text_ids": encode_text(tokenizer, row["text"]), "codes": codes,
                    "language": row.get("language", "auto")}
            if row.get("spk_emb") is not None:
                item["spk_emb"] = np.asarray(row["spk_emb"], dtype=np.float32)
            items.append(item)
            if max_samples and len(items) >= max_samples:
                break
    return items


def layout(cfg: Qwen3TTSConfig, item: dict, use_speaker: bool) -> dict:
    """Rows of one utterance (see the module docstring), as NumPy arrays
    of length T plus ``codes`` (T, G)."""
    ids = list(item["text_ids"])
    codes = np.asarray(item["codes"], dtype=np.int32)
    if codes.ndim != 2 or codes.shape[1] != cfg.num_code_groups:
        raise ValueError(f"audio_codes must be (frames, {cfg.num_code_groups}), got {codes.shape}")
    if len(ids) <= ROLE_TOKENS:
        raise ValueError("empty text")
    n = codes.shape[0]
    lang = str(item.get("language", "auto")).lower()
    if lang == "auto":
        think = [cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id]
    else:
        if lang not in cfg.codec_language_id:
            raise ValueError(f"language {lang!r} not in {sorted(cfg.codec_language_id)}")
        think = [cfg.codec_think_id, cfg.codec_think_bos_id,
                 cfg.codec_language_id[lang], cfg.codec_think_eos_id]

    text, codec, tmask, cmask, smask = [], [], [], [], []

    def row(t, c, speaker=False):
        text.append(cfg.tts_pad_token_id if t is None else t)
        codec.append(0 if c is None else c)
        tmask.append(True)
        cmask.append(c is not None)
        smask.append(speaker)

    for t in ids[:ROLE_TOKENS]:
        row(t, None)
    for c in think:
        row(None, c)
    if use_speaker:
        row(None, None, speaker=True)
    row(cfg.tts_bos_token_id, cfg.codec_pad_id)
    for t in ids[ROLE_TOKENS:]:
        row(t, cfg.codec_pad_id)
    row(cfg.tts_eos_token_id, cfg.codec_pad_id)
    row(None, cfg.codec_bos_id)
    first = len(text)                                 # row of frame 0
    for k in range(n):
        row(None, int(codes[k, 0]))
    row(None, cfg.codec_eos_token_id)

    total = len(text)
    codec = np.asarray(codec, dtype=np.int32)
    labels = np.full(total, IGNORE_INDEX, dtype=np.int32)
    labels[first - 1:total - 1] = codec[first:total]   # frames, then codec_eos
    all_codes = np.zeros((total, cfg.num_code_groups), dtype=np.int32)
    all_codes[first:first + n] = codes
    frame = np.zeros(total, dtype=bool)
    frame[first:first + n] = True
    return {"text_ids": np.asarray(text, dtype=np.int32), "codec_ids": codec,
            "text_mask": np.asarray(tmask), "codec_mask": np.asarray(cmask),
            "speaker_mask": np.asarray(smask), "frame_mask": frame,
            "codes": all_codes, "labels": labels}


def collate(cfg: Qwen3TTSConfig, items: list[dict], use_speaker: bool = True) -> dict:
    """Right-pad a list of utterances into one batch of mx arrays.

    ``use_speaker`` adds the speaker row; its content is each item's
    ``spk_emb`` when all items have one, else the model's own
    ``speaker_embedding``."""
    rows = [layout(cfg, it, use_speaker) for it in items]
    t = max(len(r["labels"]) for r in rows)
    out = {}
    for key, fill in (("text_ids", 0), ("codec_ids", 0), ("text_mask", False),
                      ("codec_mask", False), ("speaker_mask", False),
                      ("frame_mask", False), ("labels", IGNORE_INDEX)):
        arr = np.full((len(rows), t), fill, dtype=rows[0][key].dtype)
        for i, r in enumerate(rows):
            arr[i, :len(r[key])] = r[key]
        out[key] = arr
    codes = np.zeros((len(rows), t, cfg.num_code_groups), dtype=np.int32)
    for i, r in enumerate(rows):
        codes[i, :len(r["codes"])] = r["codes"]
    out["codes"] = codes
    out["frame_index"] = np.flatnonzero(out["frame_mask"].reshape(-1)).astype(np.int32)
    batch = {k: mx.array(v) for k, v in out.items()}
    if use_speaker and all("spk_emb" in it for it in items):
        batch["spk_emb"] = mx.array(np.stack([it["spk_emb"] for it in items]))
    return batch


def tts_batches(cfg: Qwen3TTSConfig, batch_size: int, use_speaker: bool = True):
    """A ``batch_fn`` for `train_sft`: length-sorted buckets, shuffled."""
    def batches(data, epoch, shuffle=True):
        order = sorted(range(len(data)), key=lambda i: len(data[i]["codes"]))
        groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if shuffle:
            np.random.default_rng(epoch).shuffle(groups)
        for g in groups:
            yield collate(cfg, [data[i] for i in g], use_speaker)
    return batches


# ── checkpoint I/O ───────────────────────────────────────────────────────────

_NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")


def _our_key(hf_key: str) -> str | None:
    """Upstream state-dict key -> Qwen3TTSTalker parameter name (None: not ours)."""
    if not hf_key.startswith("talker."):
        return None
    k = hf_key[len("talker."):]
    if k.startswith("code_predictor.model."):
        k = "code_predictor." + k[len("code_predictor.model."):]
    elif k.startswith("model."):
        k = k[len("model."):]
    if k.endswith("norm.weight") and ".layers." not in k:
        return k[: -len("norm.weight")] + "norm_weight"
    for n in _NORMS:
        if k.endswith(f".{n}.weight"):
            return k[: -len(".weight")] + "_weight"
    return k


def _hf_key(our_key: str) -> str:
    k = our_key
    if k.endswith("_weight"):
        k = k[: -len("_weight")] + ".weight"
    if k.startswith("code_predictor."):
        rest = k[len("code_predictor."):]
        inner = rest.startswith(("layers.", "norm.", "codec_embedding."))
        return "talker.code_predictor." + ("model." if inner else "") + rest
    if k.startswith(("layers.", "norm.", "codec_embedding.", "text_embedding.")):
        return "talker.model." + k
    return "talker." + k


def load_qwen3_tts(model_name_or_path: str) -> tuple[Qwen3TTSTalker, Qwen3TTSConfig]:
    """Load the talker of a Qwen3-TTS 12 Hz checkpoint (e.g.
    ``Qwen/Qwen3-TTS-12Hz-0.6B-Base``) from a local directory or the
    Hugging Face cache. Every ``talker.*`` tensor must map to a model
    parameter and the reverse; ``speaker_encoder.*`` is not loaded."""
    from .loader import _resolve_model_path

    path = _resolve_model_path(model_name_or_path)
    cfg = Qwen3TTSConfig.from_json(path / "config.json")
    model = Qwen3TTSTalker(cfg)
    weights = {}
    for hf, value in mx.load(str(path / "model.safetensors")).items():
        key = _our_key(hf)
        if key is not None:
            weights[key] = value
    weights["speaker_embedding"] = mx.zeros(
        cfg.talker.hidden_size, dtype=weights["codec_embedding.weight"].dtype)
    check_coverage(model, weights, str(path))
    model.load_weights(list(weights.items()), strict=True)
    return model, cfg


def export_checkpoint(model: Qwen3TTSTalker, source: str, out_dir: str | Path,
                      speaker_name: str | None = None, speaker_id: int = 3000) -> Path:
    """Write ``out_dir`` as an upstream checkpoint directory holding this
    (adapter-free) model: the source directory with ``model.safetensors``
    replaced. Merge adapters first (`merge_lora`).

    With ``speaker_name`` the model's ``speaker_embedding`` is stored as
    row ``speaker_id`` of the codec embedding and the config is marked
    ``custom_voice``, which is how the upstream package names a
    fine-tuned voice (``generate_custom_voice(speaker=...)``)."""
    import shutil

    from .loader import _resolve_model_path

    src = _resolve_model_path(source)
    out = Path(out_dir)
    params = dict(mlx.utils.tree_flatten(model.parameters()))
    if any("lora_" in k for k in params):
        raise ValueError("merge the adapters first (metalgrad.finetune.lora.merge_lora)")
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == "model.safetensors":
            continue
        dst = out / f.name
        if f.is_dir():
            shutil.copytree(f, dst, dirs_exist_ok=True)
        else:
            shutil.copyfile(f, dst)

    original = mx.load(str(src / "model.safetensors"))
    state = {}
    for name, value in params.items():
        if name == "speaker_embedding":
            continue
        hf = _hf_key(name)
        if hf not in original:
            raise ValueError(f"{name} -> {hf} is not a key of the source checkpoint")
        state[hf] = value.astype(original[hf].dtype)
    with open(src / "config.json") as f:
        config = json.load(f)
    if speaker_name:
        emb = state["talker.model.codec_embedding.weight"]
        onehot = (mx.arange(emb.shape[0]) == speaker_id)[:, None]
        state["talker.model.codec_embedding.weight"] = mx.where(
            onehot, model.speaker_embedding.astype(emb.dtype)[None, :], emb)
        config["tts_model_type"] = "custom_voice"
        config["talker_config"]["spk_id"] = {speaker_name: speaker_id}
        config["talker_config"]["spk_is_dialect"] = {speaker_name: False}
    else:
        # a base (voice-clone) checkpoint keeps its speaker encoder
        state.update({k: v for k, v in original.items() if k.startswith("speaker_encoder.")})
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    mx.save_safetensors(str(out / "model.safetensors"), state, metadata={"format": "pt"})
    return out


__all__ = [
    "CodePredictor",
    "Qwen3TTSConfig",
    "Qwen3TTSTalker",
    "collate",
    "encode_text",
    "export_checkpoint",
    "layout",
    "load_qwen3_tts",
    "load_tts_jsonl",
    "tts_batches",
    "tts_loss",
]
