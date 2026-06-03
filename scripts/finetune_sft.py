#!/usr/bin/env python3
"""SFT fine-tuning CLI for MetalGrad.

Usage:
    python scripts/finetune_sft.py --model Qwen/Qwen2.5-0.5B --dataset tatsu-lab/alpaca --bits 4
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx

from metalgrad.finetune.models import load_model
from metalgrad.finetune.lora import apply_lora, trainable_count
from metalgrad.finetune.data import load_sft_dataset, load_tokenizer
from metalgrad.finetune.sft import train_sft, SFTConfig
from metalgrad.finetune.memory import get_memory_mb, estimate_training_memory_mb, check_memory_budget


def main():
    parser = argparse.ArgumentParser(description="MetalGrad SFT Fine-tuning")
    parser.add_argument("--model", required=True, help="HuggingFace model name or path")
    parser.add_argument("--dataset", default="tatsu-lab/alpaca", help="Dataset name")
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8], help="Quantization bits")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--target-modules", default="q_proj,v_proj,gate_proj,up_proj",
                        help="Comma-separated target modules for LoRA")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    parser.add_argument("--max-samples", type=int, default=None, help="Max training samples")
    parser.add_argument("--save-path", default=None, help="Path to save LoRA weights")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--memory-safety-factor", type=float, default=0.75)
    parser.add_argument("--max-tokens-per-batch", type=int, default=4096)
    args = parser.parse_args()

    print(f"MetalGrad SFT — {args.model} @ int{args.bits}")
    mem = get_memory_mb()
    print(f"System memory: {mem['total_mb']:.0f}MB, Metal active: {mem['metal_active_mb']:.0f}MB")

    # Load model
    print(f"Loading model: {args.model} (bits={args.bits})...")
    t0 = time.time()
    model, cfg = load_model(args.model, bits=args.bits)
    print(f"  loaded in {time.time()-t0:.1f}s — {model.num_params/1e6:.1f}M params")

    # Apply LoRA
    targets = args.target_modules.split(",")
    n_lora = apply_lora(model, target_modules=targets, rank=args.rank, alpha=args.alpha)
    trainable, total = trainable_count(model)
    print(f"  LoRA: rank={args.rank}, targets={targets}")
    print(f"  trainable: {trainable/1e3:.1f}K / {total/1e6:.1f}M ({100*trainable/total:.2f}%)")

    # Memory check
    est = estimate_training_memory_mb(
        param_count=total, lora_param_count=trainable,
        batch_size=args.batch_size, seq_len=args.seq_len,
        hidden_dim=cfg.hidden_size, num_layers=cfg.num_hidden_layers,
        bits=args.bits, gradient_checkpointing=args.gradient_checkpointing,
    )
    print(f"  estimated memory: {est['total_mb']:.0f}MB "
          f"(model={est['model_mb']:.0f}, act={est['activation_mb']:.0f}, "
          f"opt={est['optimizer_mb']:.0f})")
    check_memory_budget(est["total_mb"], safety_factor=args.memory_safety_factor)

    # Load tokenizer and dataset
    print(f"Loading tokenizer: {args.model}...")
    tokenizer = load_tokenizer(args.model)

    print(f"Loading dataset: {args.dataset}...")
    train_data = load_sft_dataset(
        args.dataset, tokenizer, seq_len=args.seq_len,
        max_samples=args.max_samples,
    )
    print(f"  {len(train_data)} training samples")

    val_data = None
    try:
        val_data = load_sft_dataset(
            args.dataset, tokenizer, seq_len=args.seq_len,
            split="validation", max_samples=200,
        )
        print(f"  {len(val_data)} validation samples")
    except Exception:
        print("  no validation split found")

    # Train
    sft_cfg = SFTConfig(
        lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
        seq_len=args.seq_len, gradient_checkpointing=args.gradient_checkpointing,
        memory_safety_factor=args.memory_safety_factor,
        max_tokens_per_batch=args.max_tokens_per_batch,
    )

    save_path = args.save_path or f"outputs/sft-{args.model.split('/')[-1]}-lora.npz"
    train_sft(model, train_data, val_data, cfg=sft_cfg, save_path=save_path)


if __name__ == "__main__":
    main()
