"""Supervised Fine-Tuning (SFT) trainer using metalgrad ops."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.utils

from metalgrad.ops import cross_entropy_per_token, clip_grad_norm, adamw_step
from metalgrad.finetune.memory import log_memory, clear_cache


@dataclass
class SFTConfig:
    lr: float = 2e-4
    min_lr: float = 0.0
    warmup_steps: int = 50
    epochs: int = 3
    batch_size: int = 2
    seq_len: int = 512
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 500
    gradient_accumulation: int = 1
    gradient_checkpointing: bool = True
    memory_safety_factor: float = 0.75
    max_tokens_per_batch: int = 4096


def cosine_schedule(step: int, total_steps: int, cfg: SFTConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(total_steps - cfg.warmup_steps, 1)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def _init_optimizer_state(model: nn.Module) -> list[tuple[str, mx.array, mx.array]]:
    """Initialize AdamW (m, v) states for trainable parameters."""
    state = []
    for name, param in mlx.utils.tree_flatten(model.trainable_parameters()):
        m = mx.zeros_like(param)
        v = mx.zeros_like(param)
        state.append((name, m, v))
    return state


def train_sft(
    model: nn.Module,
    train_data: list[dict],
    val_data: list[dict] | None = None,
    cfg: SFTConfig | None = None,
    save_path: str | None = None,
):
    """Run SFT training loop.

    Args:
        model: CausalLM with LoRA applied and base frozen.
        train_data: list of {input_ids, labels} dicts from data.load_sft_dataset.
        val_data: optional validation set.
        cfg: training config.
        save_path: path to save LoRA checkpoints.
    """
    if cfg is None:
        cfg = SFTConfig()

    from metalgrad.finetune.data import batch_iterator

    opt_state = _init_optimizer_state(model)
    total_steps = (len(train_data) // cfg.batch_size) * cfg.epochs // cfg.gradient_accumulation

    print(f"SFT: {len(train_data)} samples, {total_steps} steps, "
          f"lr={cfg.lr}, batch={cfg.batch_size}, seq={cfg.seq_len}")

    def loss_fn(model, input_ids, labels):
        logits = model(input_ids)
        B, T, V = logits.shape
        mask = (labels != 0).reshape(B * T).astype(logits.dtype)  # ignore padding (id 0)
        per_tok = cross_entropy_per_token(logits.reshape(B * T, V), labels.reshape(B * T))
        # masked mean: padded positions contribute neither loss nor gradient
        return mx.sum(per_tok * mask) / mx.maximum(mask.sum(), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    global_step = 0
    accum_loss = 0.0
    accum_grads = None
    best_val_loss = float("inf")
    t0 = time.time()

    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        n_batches = 0

        for batch in batch_iterator(
            train_data, cfg.batch_size,
            max_tokens_per_batch=cfg.max_tokens_per_batch,
            shuffle=True, seed=epoch,
        ):
            loss, grads = loss_and_grad(model, batch["input_ids"], batch["labels"])
            accum_loss += loss
            # accumulate the gradient trees across micro-batches, not just the loss
            accum_grads = grads if accum_grads is None else \
                mlx.utils.tree_map(lambda a, b: a + b, accum_grads, grads)

            if (n_batches + 1) % cfg.gradient_accumulation == 0:
                global_step += 1
                epoch_steps += 1
                lr = cosine_schedule(global_step, total_steps, cfg)

                if cfg.gradient_accumulation > 1:
                    accum_grads = mlx.utils.tree_map(
                        lambda g: g / cfg.gradient_accumulation, accum_grads)
                grad_list = [v for _, v in mlx.utils.tree_flatten(accum_grads)]
                _, clipped_grads = clip_grad_norm(grad_list, cfg.max_grad_norm)

                trainable = list(mlx.utils.tree_flatten(model.trainable_parameters()))
                new_state = []
                updates = []
                for (name, param), grad, (sname, m, v) in zip(trainable, clipped_grads, opt_state):
                    new_param, new_m, new_v = adamw_step(
                        param, grad, m, v,
                        lr=lr, weight_decay=cfg.weight_decay, step=global_step,
                    )
                    updates.append((name, new_param))
                    new_state.append((sname, new_m, new_v))
                opt_state = new_state

                model.load_weights(updates, strict=False)
                mx.eval(loss, *[p for _, p in updates])

                epoch_loss += float(accum_loss) / cfg.gradient_accumulation
                accum_loss = 0.0
                accum_grads = None

                if global_step % cfg.log_every == 0:
                    elapsed = time.time() - t0
                    avg_loss = epoch_loss / max(epoch_steps, 1)
                    log_memory(global_step, avg_loss)
                    print(f"  epoch {epoch+1}/{cfg.epochs} | step {global_step}/{total_steps} | "
                          f"lr {lr:.2e} | loss {avg_loss:.4f} | {elapsed:.1f}s")

                if global_step % 50 == 0:
                    clear_cache()

                if val_data and global_step % cfg.eval_every == 0:
                    val_loss = evaluate(model, val_data, cfg)
                    print(f"  val_loss={val_loss:.4f}")
                    if val_loss < best_val_loss and save_path:
                        best_val_loss = val_loss
                        from metalgrad.finetune.lora import save_lora
                        save_lora(model, save_path)
                        print(f"  saved best checkpoint → {save_path}")

            n_batches += 1

    elapsed = time.time() - t0
    print(f"SFT done: {global_step} steps in {elapsed:.1f}s")
    return global_step


def evaluate(model: nn.Module, val_data: list[dict], cfg: SFTConfig) -> float:
    """Compute validation loss."""
    from metalgrad.finetune.data import batch_iterator

    total_loss = 0.0
    n = 0
    for batch in batch_iterator(val_data, cfg.batch_size, shuffle=False, seed=0):
        logits = model(batch["input_ids"])
        B, T, V = logits.shape
        labels = batch["labels"]
        mask = (labels != 0).reshape(B * T).astype(logits.dtype)
        per_tok = cross_entropy_per_token(logits.reshape(B * T, V), labels.reshape(B * T))
        loss = mx.sum(per_tok * mask) / mx.maximum(mask.sum(), 1.0)
        mx.eval(loss)
        total_loss += float(loss)
        n += 1
    return total_loss / max(n, 1)
