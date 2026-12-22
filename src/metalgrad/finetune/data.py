"""Dataset loading and tokenization for SFT / DPO / PPO."""
from __future__ import annotations

from typing import Iterator

import mlx.core as mx
import numpy as np

# Label value for padded positions. Every loss in this package passes it
# as `ignore_index`, so padding adds no loss and no gradient. Token id 0
# is a real token in most vocabularies and cannot serve as the marker.
IGNORE_INDEX = -100


def load_tokenizer(model_name_or_path: str):
    """Load a HuggingFace tokenizer."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    except ImportError:
        raise ImportError("pip install transformers  # needed for tokenizer loading")


def load_sft_dataset(
    dataset_name: str,
    tokenizer,
    seq_len: int = 512,
    split: str = "train",
    max_samples: int | None = None,
    prompt_template: str = "### Instruction:\n{instruction}\n\n### Response:\n{output}",
) -> list[dict[str, mx.array]]:
    """Load an instruction-following dataset and tokenize.

    Returns list of {input_ids: (T,), labels: (T,)} dicts where labels
    are shifted input_ids (next-token prediction).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets  # needed for dataset loading")

    ds = load_dataset(dataset_name, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    samples = []
    for row in ds:
        text = _format_sft_row(row, prompt_template)
        tokens = tokenizer.encode(text, add_special_tokens=True)
        if len(tokens) < 4:
            continue
        tokens = tokens[:seq_len + 1]
        ids = mx.array(tokens[:-1], dtype=mx.int32)
        labels = mx.array(tokens[1:], dtype=mx.int32)
        samples.append({"input_ids": ids, "labels": labels})

    return samples


def _format_sft_row(row: dict, template: str) -> str:
    """Format a dataset row using the template."""
    if "instruction" in row and "output" in row:
        return template.format(**row)
    if "text" in row:
        return row["text"]
    if "content" in row:
        return row["content"]
    raise ValueError(f"Unknown dataset format: {list(row.keys())}")


def load_dpo_dataset(
    dataset_name: str,
    tokenizer,
    seq_len: int = 512,
    split: str = "train",
    max_samples: int | None = None,
) -> list[dict[str, mx.array]]:
    """Load a preference dataset for DPO.

    Returns list of {chosen_ids, chosen_labels, rejected_ids, rejected_labels}.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    ds = load_dataset(dataset_name, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    samples = []
    for row in ds:
        chosen_text = _extract_text(row, "chosen")
        rejected_text = _extract_text(row, "rejected")
        if not chosen_text or not rejected_text:
            continue

        c_tok = tokenizer.encode(chosen_text, add_special_tokens=True)[:seq_len + 1]
        r_tok = tokenizer.encode(rejected_text, add_special_tokens=True)[:seq_len + 1]
        if len(c_tok) < 4 or len(r_tok) < 4:
            continue

        samples.append({
            "chosen_ids": mx.array(c_tok[:-1], dtype=mx.int32),
            "chosen_labels": mx.array(c_tok[1:], dtype=mx.int32),
            "rejected_ids": mx.array(r_tok[:-1], dtype=mx.int32),
            "rejected_labels": mx.array(r_tok[1:], dtype=mx.int32),
        })

    return samples


def _extract_text(row: dict, key: str) -> str:
    val = row.get(key, "")
    if isinstance(val, list):
        return " ".join(turn.get("content", "") for turn in val if isinstance(turn, dict))
    return str(val)


def batch_iterator(
    samples: list[dict],
    batch_size: int,
    max_tokens_per_batch: int = 4096,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[dict[str, mx.array]]:
    """Yield padded batches from a list of tokenized samples.

    Keys ending in ``labels`` are padded with ``IGNORE_INDEX``; every
    other key (token ids) with 0.
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    if shuffle:
        rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch_samples = [samples[i] for i in batch_idx]

        keys = list(batch_samples[0].keys())
        result = {}
        for key in keys:
            seqs = [s[key] for s in batch_samples]
            max_len = min(max(s.shape[0] for s in seqs), max_tokens_per_batch // len(seqs))
            padded = []
            for s in seqs:
                s = s[:max_len]
                if s.shape[0] < max_len:
                    pad_value = IGNORE_INDEX if key.endswith("labels") else 0
                    pad = mx.full((max_len - s.shape[0],), pad_value, dtype=s.dtype)
                    s = mx.concatenate([s, pad])
                padded.append(s)
            result[key] = mx.stack(padded)

        yield result
