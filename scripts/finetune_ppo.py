#!/usr/bin/env python3
"""PPO fine-tuning CLI for MetalGrad.

Usage:
    python scripts/finetune_ppo.py --model Qwen/Qwen2.5-0.5B --bits 4 --reward heuristic
"""
from __future__ import annotations

import argparse
import numpy as np

import mlx.core as mx

from metalgrad.finetune.models import load_model
from metalgrad.finetune.lora import apply_lora, trainable_count
from metalgrad.finetune.ppo import train_ppo, ValueHead, heuristic_reward, PPOConfig
from metalgrad.finetune.memory import get_memory_mb


def main():
    parser = argparse.ArgumentParser(description="MetalGrad PPO Fine-tuning")
    parser.add_argument("--model", required=True)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--target-modules", default="q_proj,v_proj,gate_proj,up_proj")
    parser.add_argument("--reward", default="heuristic", choices=["heuristic"])
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num-rounds", type=int, default=10)
    parser.add_argument("--rollout-size", type=int, default=32)
    parser.add_argument("--max-gen-len", type=int, default=128)
    parser.add_argument("--save-path", default=None)
    args = parser.parse_args()

    print(f"MetalGrad PPO — {args.model} @ int{args.bits}")

    model, cfg = load_model(args.model, bits=args.bits)
    targets = args.target_modules.split(",")
    apply_lora(model, target_modules=targets, rank=args.rank)
    trainable, total = trainable_count(model)
    print(f"  LoRA: trainable={trainable/1e3:.1f}K / {total/1e6:.1f}M")

    value_head = ValueHead(cfg.hidden_size)

    rng = np.random.default_rng(42)
    prompts = [mx.array(rng.integers(1, 1000, rng.integers(5, 20)), dtype=mx.int32)
               for _ in range(100)]

    reward_fn = heuristic_reward
    print(f"  reward: {args.reward}")

    ppo_cfg = PPOConfig(
        lr=args.lr,
        num_rollout_rounds=args.num_rounds,
        rollout_size=args.rollout_size,
        max_gen_len=args.max_gen_len,
    )

    save_path = args.save_path or f"outputs/ppo-{args.model.split('/')[-1]}-lora.npz"
    train_ppo(model, value_head, prompts, reward_fn, cfg=ppo_cfg, save_path=save_path)


if __name__ == "__main__":
    main()
