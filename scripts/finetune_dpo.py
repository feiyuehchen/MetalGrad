#!/usr/bin/env python3
"""DPO fine-tuning CLI for MetalGrad.

Usage:
    python scripts/finetune_dpo.py --model Qwen/Qwen2.5-0.5B --dataset Anthropic/hh-rlhf --bits 4
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx

from metalgrad.finetune.models import load_model
from metalgrad.finetune.lora import apply_lora, trainable_count
from metalgrad.finetune.data import load_dpo_dataset, load_tokenizer
from metalgrad.finetune.dpo import train_dpo, precompute_ref_logprobs, DPOConfig
from metalgrad.finetune.memory import get_memory_mb


def main():
    parser = argparse.ArgumentParser(description="MetalGrad DPO Fine-tuning")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="Anthropic/hh-rlhf")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--target-modules", default="q_proj,v_proj,gate_proj,up_proj")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--save-path", default=None)
    args = parser.parse_args()

    print(f"MetalGrad DPO — {args.model} @ int{args.bits}")

    model, cfg = load_model(args.model, bits=args.bits)
    targets = args.target_modules.split(",")
    apply_lora(model, target_modules=targets, rank=args.rank)
    trainable, total = trainable_count(model)
    print(f"  LoRA: trainable={trainable/1e3:.1f}K / {total/1e6:.1f}M")

    tokenizer = load_tokenizer(args.model)
    train_data = load_dpo_dataset(args.dataset, tokenizer, seq_len=args.seq_len,
                                  max_samples=args.max_samples)
    print(f"  {len(train_data)} preference pairs")

    print("  pre-computing reference log-probs...")
    t0 = time.time()
    train_data = precompute_ref_logprobs(model, train_data)
    print(f"  done in {time.time()-t0:.1f}s")

    dpo_cfg = DPOConfig(beta=args.beta, lr=args.lr, epochs=args.epochs)
    save_path = args.save_path or f"outputs/dpo-{args.model.split('/')[-1]}-lora.npz"
    train_dpo(model, train_data, cfg=dpo_cfg, save_path=save_path)


if __name__ == "__main__":
    main()
