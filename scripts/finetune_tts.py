#!/usr/bin/env python3
"""LoRA fine-tuning of the Qwen3-TTS talker (codec-token TTS LM) on MLX.

    python scripts/finetune_tts.py --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \\
        --data train.jsonl --speaker-name my_voice --export outputs/my_voice

``train.jsonl`` comes from ``scripts/prepare_qwen3_tts_data.py``: ``text``,
``audio_codes`` and (optionally) ``spk_emb`` per line. ``--export`` merges
the adapters and writes an upstream-format checkpoint that the ``qwen-tts``
package can synthesise from.
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np

from metalgrad.finetune.data import load_tokenizer
from metalgrad.finetune.lora import apply_lora, merge_lora, trainable_count
from metalgrad.finetune.models.qwen3_tts import (
    export_checkpoint,
    load_qwen3_tts,
    load_tts_jsonl,
    tts_batches,
    tts_loss,
)
from metalgrad.finetune.sft import SFTConfig, train_sft


def main():
    ap = argparse.ArgumentParser(description="MetalGrad Qwen3-TTS LoRA")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="jsonl with text + audio_codes")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default: rank")
    ap.add_argument("--target-modules", default="q_proj,v_proj,gate_proj,up_proj")
    ap.add_argument("--speaker-name", default=None,
                    help="train one fixed voice: the mean spk_emb of the data becomes the "
                         "model's speaker embedding and --export writes a custom-voice checkpoint")
    ap.add_argument("--train-speaker", action="store_true",
                    help="also train the speaker embedding (with --speaker-name)")
    ap.add_argument("--no-speaker", action="store_true", help="no speaker row at all")
    ap.add_argument("--sub-weight", type=float, default=0.3,
                    help="weight of the code-predictor loss")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="truncate utterances")
    ap.add_argument("--val-samples", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                    action="store_false", default=True)
    ap.add_argument("--save-path", default=None)
    ap.add_argument("--export", default=None, metavar="DIR",
                    help="merge adapters and write an upstream-format checkpoint here")
    args = ap.parse_args()

    t0 = time.time()
    model, cfg = load_qwen3_tts(args.model)
    data = load_tts_jsonl(args.data, load_tokenizer(args.model), args.max_samples,
                          args.max_frames)
    have_spk = all("spk_emb" in d for d in data)

    if args.no_speaker:
        use_speaker = False
    elif args.speaker_name:
        if not have_spk and not args.train_speaker:
            raise SystemExit("--speaker-name needs spk_emb in the data, or --train-speaker")
        if have_spk:
            mean = np.mean([d["spk_emb"] for d in data], axis=0)
            model.speaker_embedding = mx.array(mean).astype(model.speaker_embedding.dtype)
        for d in data:
            d.pop("spk_emb", None)            # use the model's embedding in every batch
        use_speaker = True
    else:
        use_speaker = have_spk
        if not have_spk:
            print("  no spk_emb in the data: training without a speaker row")

    apply_lora(model, target_modules=args.target_modules.split(","), rank=args.rank,
               alpha=args.alpha or args.rank)
    if args.train_speaker:
        if not args.speaker_name:
            raise SystemExit("--train-speaker needs --speaker-name")
        model.unfreeze(keys=["speaker_embedding"], recurse=False)
    mx.eval(model.parameters())
    trainable, total = trainable_count(model)
    frames = sum(len(d["codes"]) for d in data)
    print(f"MetalGrad Qwen3-TTS LoRA: {args.model}")
    print(f"  loaded in {time.time() - t0:.1f}s; trainable {trainable / 1e6:.2f}M / "
          f"{total / 1e6:.1f}M ({100 * trainable / total:.2f}%)")
    print(f"  {len(data)} utterances, {frames} frames ({frames / 12.5:.0f} s of audio), "
          f"speaker row: {use_speaker}")

    val = data[:args.val_samples] if args.val_samples else None
    train = data[args.val_samples:]
    batch_fn = tts_batches(cfg, args.batch_size, use_speaker)

    def loss_fn(model, batch):
        return tts_loss(model, batch, args.sub_weight)

    sft = SFTConfig(lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                    warmup_steps=args.warmup_steps, log_every=args.log_every,
                    eval_every=10 ** 9, gradient_checkpointing=args.gradient_checkpointing)
    probe = val or train[:min(len(train), 8)]

    def report(tag):
        mains, subs = [], []
        for batch in batch_fn(probe, 0, shuffle=False):
            m, s = model.losses(batch)
            mains.append(float(m)); subs.append(float(s))
        print(f"  {tag}: first-codebook loss {np.mean(mains):.4f}, "
              f"code-predictor loss {np.mean(subs):.4f} "
              f"({'validation' if val else 'first training samples'})")

    report("before")
    save_path = args.save_path or f"outputs/tts-{args.model.split('/')[-1]}-lora.npz"
    mx.reset_peak_memory()
    t0 = time.time()
    steps = train_sft(model, train, None, cfg=sft, save_path=save_path,
                      loss_fn=loss_fn, batch_fn=batch_fn)
    dt = time.time() - t0
    report("after ")
    if steps:
        print(f"  {dt / steps * 1e3:.0f} ms/step, peak Metal memory "
              f"{mx.get_peak_memory() / 1e6:.0f} MB")

    if args.export:
        merge_lora(model)
        out = export_checkpoint(model, args.model, args.export, args.speaker_name)
        print(f"  exported merged checkpoint -> {out}")


if __name__ == "__main__":
    main()
