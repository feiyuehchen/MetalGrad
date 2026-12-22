#!/usr/bin/env python3
"""LoRA fine-tuning of a looped (weight-shared) transformer.

Two kinds of model:

  # a natively looped checkpoint (Ouro): adapters per loop or shared
  python scripts/finetune_looped.py --model ByteDance/Ouro-1.4B \\
      --dataset tatsu-lab/alpaca --max-samples 200

  # a standard LM turned into a looped one: layers 4..12 become one
  # 2-layer block run 4 times, each loop with an SVD-initialised adapter
  python scripts/finetune_looped.py --model meta-llama/Llama-3.2-1B-Instruct \\
      --loopify 4:12:4 --rank 64 --dataset tatsu-lab/alpaca --max-samples 200
"""
from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx

from metalgrad.finetune.data import load_sft_dataset, load_text_dataset, load_tokenizer
from metalgrad.finetune.lora import apply_loop_lora, apply_lora, trainable_count
from metalgrad.finetune.memory import get_memory_mb
from metalgrad.finetune.models import load_model, load_ouro, loopify
from metalgrad.finetune.models.loader import _quantize_safe, _resolve_model_path
from metalgrad.finetune.sft import SFTConfig, evaluate, train_sft
from metalgrad.ops import cross_entropy
from metalgrad.finetune.data import IGNORE_INDEX

ALL_LINEARS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


def build(args):
    """Returns (model, description)."""
    path = _resolve_model_path(args.model)
    with open(path / "config.json") as f:
        model_type = json.load(f).get("model_type")

    if model_type == "ouro":
        if args.loopify:
            raise SystemExit("--loopify is for standard LMs; Ouro is already looped")
        model, _ = load_ouro(args.model, bits=args.bits)
        targets = (args.target_modules or "q_proj,v_proj,gate_proj,up_proj").split(",")
        if args.adapter == "per-loop":
            apply_loop_lora(model, model.loop, model.n_loops, target_modules=targets,
                            rank=args.rank, alpha=args.alpha or args.rank)
        else:
            apply_lora(model, target_modules=targets, rank=args.rank,
                       alpha=args.alpha or args.rank)
        return model, f"Ouro, {len(model.loop)} layers x {model.n_loops} loops, {args.adapter} LoRA"

    if not args.loopify:
        raise SystemExit(f"{args.model} is a standard LM: pass --loopify START:END:N_LOOPS")
    start, end, n_loops = (int(v) for v in args.loopify.split(":"))
    base, _ = load_model(args.model)
    targets = (args.target_modules or ALL_LINEARS).split(",")
    model = loopify(base, start=start, end=end, n_loops=n_loops, rank=args.rank,
                    alpha=args.alpha, target_modules=targets, init=args.init)
    if args.bits:
        _quantize_safe(model, bits=args.bits)
    return model, (f"layers [{start},{end}) -> {len(model.loop)}-layer block x {n_loops} "
                   f"loops, per-loop LoRA ({args.init} init)")


def main():
    ap = argparse.ArgumentParser(description="MetalGrad looped-transformer LoRA")
    ap.add_argument("--model", required=True, help="Hugging Face name or local path")
    ap.add_argument("--loopify", default=None, metavar="START:END:N_LOOPS",
                    help="tie layers [START, END) of a standard LM into N_LOOPS loops")
    ap.add_argument("--init", default="svd", choices=["svd", "zero"],
                    help="--loopify adapter init: low-rank fit of the original layers, or zero")
    ap.add_argument("--adapter", default="per-loop", choices=["per-loop", "shared"],
                    help="Ouro: one adapter per loop, or one shared by all loops")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default: rank (scale 1)")
    ap.add_argument("--target-modules", default=None)
    ap.add_argument("--bits", type=int, default=None, choices=[4, 8],
                    help="quantize the frozen base (after --loopify)")
    ap.add_argument("--exit", default="last", choices=["last", "expected"],
                    help="Ouro loss: last-loop logits, or logits averaged with the exit gate")
    ap.add_argument("--dataset", default=None, help="Hugging Face dataset name")
    ap.add_argument("--text-file", default=None, help="one sample per line")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--val-samples", type=int, default=0,
                    help="hold out this many samples for validation")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                    action="store_false", default=True)
    ap.add_argument("--save-path", default=None)
    args = ap.parse_args()
    if bool(args.dataset) == bool(args.text_file):
        raise SystemExit("pass exactly one of --dataset and --text-file")

    t0 = time.time()
    model, what = build(args)
    mx.eval(model.parameters())
    trainable, total = trainable_count(model)
    print(f"MetalGrad looped LoRA: {args.model}\n  {what}")
    print(f"  loaded in {time.time() - t0:.1f}s; depth {model.effective_depth} block "
          f"applications; trainable {trainable / 1e6:.2f}M / {total / 1e6:.1f}M "
          f"({100 * trainable / total:.2f}%)")

    tokenizer = load_tokenizer(args.model)
    if args.text_file:
        data = load_text_dataset(args.text_file, tokenizer, args.seq_len, args.max_samples)
    else:
        data = load_sft_dataset(args.dataset, tokenizer, seq_len=args.seq_len,
                                max_samples=args.max_samples)
    val = data[:args.val_samples] if args.val_samples else None
    train = data[args.val_samples:]
    print(f"  {len(train)} training samples, {len(val or [])} validation")

    def loss_fn(model, batch):
        logits = model(batch["input_ids"], exit=args.exit)
        return cross_entropy(logits, batch["labels"], ignore_index=IGNORE_INDEX)

    cfg = SFTConfig(lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                    seq_len=args.seq_len, warmup_steps=args.warmup_steps,
                    log_every=args.log_every, eval_every=10 ** 9,
                    gradient_checkpointing=args.gradient_checkpointing)
    probe = val or train[:min(len(train), 8)]
    before = evaluate(model, probe, cfg, loss_fn=loss_fn)
    print(f"  loss before: {before:.4f} ({'validation' if val else 'first training samples'})")

    save_path = args.save_path or f"outputs/looped-{args.model.split('/')[-1]}-lora.npz"
    mx.reset_peak_memory()
    t0 = time.time()
    steps = train_sft(model, train, None, cfg=cfg, save_path=save_path, loss_fn=loss_fn)
    dt = time.time() - t0
    after = evaluate(model, probe, cfg, loss_fn=loss_fn)
    print(f"  loss after:  {after:.4f}  ({before:.4f} -> {after:.4f})")
    if steps:
        print(f"  {dt / steps * 1e3:.0f} ms/step, peak Metal memory "
              f"{mx.get_peak_memory() / 1e6:.0f} MB, system "
              f"{get_memory_mb()['total_mb']:.0f} MB")


if __name__ == "__main__":
    main()
