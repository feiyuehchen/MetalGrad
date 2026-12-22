"""Supervised Fine-Tuning (SFT) trainer using metalgrad ops."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.utils

from metalgrad.ops import cross_entropy, clip_grad_norm, adamw_step
from metalgrad.finetune.data import IGNORE_INDEX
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


def default_loss(model: nn.Module, batch: dict) -> mx.array:
    """Next-token cross-entropy on ``batch["input_ids"]`` / ``batch["labels"]``.

    Mean over real tokens: padded labels (IGNORE_INDEX) add neither loss
    nor gradient, and do not count in the denominator."""
    return cross_entropy(model(batch["input_ids"]), batch["labels"],
                         ignore_index=IGNORE_INDEX)


def _default_batches(cfg: SFTConfig):
    from metalgrad.finetune.data import batch_iterator

    def batches(data, epoch, shuffle=True):
        return batch_iterator(data, cfg.batch_size,
                              max_tokens_per_batch=cfg.max_tokens_per_batch,
                              shuffle=shuffle, seed=epoch)
    return batches


def train_sft(
    model: nn.Module,
    train_data: list[dict],
    val_data: list[dict] | None = None,
    cfg: SFTConfig | None = None,
    save_path: str | None = None,
    *,
    loss_fn=None,
    batch_fn=None,
):
    """Run SFT training loop.

    Args:
        model: a model with adapters applied and the base frozen.
        train_data: list of {input_ids, labels} dicts from data.load_sft_dataset.
        val_data: optional validation set.
        cfg: training config.
        save_path: path to save LoRA checkpoints: the best one when there
            is validation data, and always the final one when training
            ends without a validation save.
        loss_fn: ``loss_fn(model, batch) -> scalar``. Default: next-token
            cross-entropy (`default_loss`).
        batch_fn: ``batch_fn(data, epoch, shuffle=True) -> iterable of
            batches`` (dicts of arrays). Default: `batch_iterator` padding.
    """
    if cfg is None:
        cfg = SFTConfig()
    loss_fn = default_loss if loss_fn is None else loss_fn
    batch_fn = _default_batches(cfg) if batch_fn is None else batch_fn
    saved = False

    if hasattr(model, "gradient_checkpointing"):
        model.gradient_checkpointing = cfg.gradient_checkpointing

    opt_state = _init_optimizer_state(model)
    total_steps = (len(train_data) // cfg.batch_size) * cfg.epochs // cfg.gradient_accumulation

    print(f"SFT: {len(train_data)} samples, {total_steps} steps, "
          f"lr={cfg.lr}, batch={cfg.batch_size}, seq={cfg.seq_len}")

    loss_and_grad = nn.value_and_grad(model, lambda batch: loss_fn(model, batch))

    global_step = 0
    accum_loss = 0.0
    accum_grads = None
    best_val_loss = float("inf")
    t0 = time.time()

    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        n_batches = 0

        for batch in batch_fn(train_data, epoch):
            loss, grads = loss_and_grad(batch)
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
                    val_loss = evaluate(model, val_data, cfg,
                                        loss_fn=loss_fn, batch_fn=batch_fn)
                    print(f"  val_loss={val_loss:.4f}")
                    if val_loss < best_val_loss and save_path:
                        best_val_loss = val_loss
                        from metalgrad.finetune.lora import save_lora
                        save_lora(model, save_path)
                        saved = True
                        print(f"  saved best checkpoint → {save_path}")

            n_batches += 1

    elapsed = time.time() - t0
    print(f"SFT done: {global_step} steps in {elapsed:.1f}s")
    if save_path and not saved and global_step > 0:
        # no validation save happened: keep the final adapters, or the
        # run would end with nothing on disk
        from metalgrad.finetune.lora import save_lora
        save_lora(model, save_path)
        print(f"  saved final adapters → {save_path}")
    return global_step


def evaluate(model: nn.Module, val_data: list[dict], cfg: SFTConfig,
             *, loss_fn=None, batch_fn=None) -> float:
    """Compute validation loss (mean over batches)."""
    loss_fn = default_loss if loss_fn is None else loss_fn
    batch_fn = _default_batches(cfg) if batch_fn is None else batch_fn

    total_loss = 0.0
    n = 0
    for batch in batch_fn(val_data, 0, shuffle=False):
        loss = loss_fn(model, batch)
        mx.eval(loss)
        total_loss += float(loss)
        n += 1
    return total_loss / max(n, 1)
