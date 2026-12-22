"""Direct Preference Optimization (DPO) trainer.

DPO loss:
  L = -log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))

where log_ratio = log_pi_policy(y|x) - log_pi_ref(y|x)
and log_pi(y|x) = sum_t log P(y_t | y_<t, x)

Uses metalgrad's fused cross_entropy_per_token to avoid materializing
softmax tensors when computing per-token log-probs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.utils
from mlx import nn

from metalgrad.finetune.data import IGNORE_INDEX
from metalgrad.finetune.memory import clear_cache, log_memory
from metalgrad.ops import (
    adamw_step,
    clip_grad_norm,
    cross_entropy_per_token,
    log_sigmoid,
)


@dataclass
class DPOConfig:
    beta: float = 0.1
    lr: float = 5e-5
    warmup_steps: int = 20
    epochs: int = 1
    batch_size: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    log_every: int = 10
    max_tokens_per_batch: int = 4096


def compute_log_probs(model: nn.Module, input_ids: mx.array, labels: mx.array) -> mx.array:
    """Compute the sum of per-token log-probabilities of each sequence.

    Returns (B,): sum_t log P(labels_t | input_ids_<=t).
    Uses metalgrad's fused cross_entropy_per_token (online softmax,
    no materialized softmax tensor).
    """
    # input_ids / labels arrive already next-token aligned from data.py
    # (ids = tokens[:-1], labels = tokens[1:]), so logits[:, t] predicts
    # labels[:, t] directly — do NOT shift again here (matches SFT/PPO).
    # Padded label positions (IGNORE_INDEX) add 0, so a sequence scores
    # the same alone and inside a padded batch.
    per_token_loss = cross_entropy_per_token(
        model(input_ids), labels, ignore_index=IGNORE_INDEX)
    return -mx.sum(per_token_loss, axis=-1)


def dpo_loss(
    policy_model: nn.Module,
    chosen_ids: mx.array,
    chosen_labels: mx.array,
    rejected_ids: mx.array,
    rejected_labels: mx.array,
    ref_logprobs_chosen: mx.array,
    ref_logprobs_rejected: mx.array,
    beta: float = 0.1,
) -> tuple[mx.array, dict]:
    """Compute DPO loss.

    Args:
        policy_model: the model being trained.
        chosen_ids, chosen_labels: (B, T_c) chosen sequence.
        rejected_ids, rejected_labels: (B, T_r) rejected sequence.
        ref_logprobs_chosen: (B,) pre-computed reference log-probs.
        ref_logprobs_rejected: (B,) pre-computed reference log-probs.
        beta: temperature parameter.

    Returns:
        (scalar loss, metrics dict).
    """
    pi_chosen = compute_log_probs(policy_model, chosen_ids, chosen_labels)
    pi_rejected = compute_log_probs(policy_model, rejected_ids, rejected_labels)

    log_ratio_chosen = pi_chosen - ref_logprobs_chosen
    log_ratio_rejected = pi_rejected - ref_logprobs_rejected

    reward_margin = beta * (log_ratio_chosen - log_ratio_rejected)
    loss = -mx.mean(log_sigmoid(reward_margin))

    metrics = {
        "loss": loss,
        "reward_margin": mx.mean(reward_margin),
        "chosen_reward": mx.mean(log_ratio_chosen),
        "rejected_reward": mx.mean(log_ratio_rejected),
    }
    return loss, metrics


def precompute_ref_logprobs(
    model: nn.Module,
    data: list[dict],
    batch_size: int = 1,
) -> list[dict]:
    """Pre-compute reference model log-probs for the whole dataset.

    Adds 'ref_logprobs_chosen' and 'ref_logprobs_rejected' to each sample.
    This avoids running the reference model during training.
    """
    for i in range(0, len(data), batch_size):
        batch = data[i : i + batch_size]
        for sample in batch:
            c_ids = sample["chosen_ids"][None]
            c_labels = sample["chosen_labels"][None]
            r_ids = sample["rejected_ids"][None]
            r_labels = sample["rejected_labels"][None]

            ref_c = compute_log_probs(model, c_ids, c_labels)
            ref_r = compute_log_probs(model, r_ids, r_labels)
            mx.eval(ref_c, ref_r)

            sample["ref_logprobs_chosen"] = ref_c.squeeze()
            sample["ref_logprobs_rejected"] = ref_r.squeeze()

    return data


def train_dpo(
    model: nn.Module,
    train_data: list[dict],
    cfg: DPOConfig | None = None,
    save_path: str | None = None,
):
    """Run DPO training loop.

    ``train_data`` should already have ``ref_logprobs_chosen`` and
    ``ref_logprobs_rejected`` (call ``precompute_ref_logprobs`` first).
    """
    if cfg is None:
        cfg = DPOConfig()

    import numpy as np
    total_steps = (len(train_data) // cfg.batch_size) * cfg.epochs
    print(f"DPO: {len(train_data)} pairs, {total_steps} steps, beta={cfg.beta}, lr={cfg.lr}")

    opt_state = []
    for name, param in mlx.utils.tree_flatten(model.trainable_parameters()):
        opt_state.append((name, mx.zeros_like(param), mx.zeros_like(param)))

    def loss_fn(model, c_ids, c_labels, r_ids, r_labels, ref_c, ref_r):
        loss, _ = dpo_loss(model, c_ids, c_labels, r_ids, r_labels, ref_c, ref_r, beta=cfg.beta)
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    global_step = 0
    t0 = time.time()
    rng = np.random.default_rng(42)

    for _epoch in range(cfg.epochs):
        indices = np.arange(len(train_data))
        rng.shuffle(indices)

        for idx in indices:
            sample = train_data[idx]
            c_ids = sample["chosen_ids"][None]
            c_labels = sample["chosen_labels"][None]
            r_ids = sample["rejected_ids"][None]
            r_labels = sample["rejected_labels"][None]
            ref_c = sample["ref_logprobs_chosen"][None]
            ref_r = sample["ref_logprobs_rejected"][None]

            loss, grads = loss_and_grad(
                model, c_ids, c_labels, r_ids, r_labels, ref_c, ref_r)

            global_step += 1
            warmup_frac = min(global_step / max(cfg.warmup_steps, 1), 1.0)
            lr = cfg.lr * warmup_frac

            grad_list = [v for _, v in mlx.utils.tree_flatten(grads)]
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

            if global_step % cfg.log_every == 0:
                _, metrics = dpo_loss(
                    model, c_ids, c_labels, r_ids, r_labels, ref_c, ref_r, beta=cfg.beta)
                mx.eval(*metrics.values())
                log_memory(global_step, float(metrics["loss"]))
                print(f"  step {global_step}/{total_steps} | lr {lr:.2e} | "
                      f"loss {float(metrics['loss']):.4f} | "
                      f"margin {float(metrics['reward_margin']):.4f}")

            if global_step % 50 == 0:
                clear_cache()

    elapsed = time.time() - t0
    print(f"DPO done: {global_step} steps in {elapsed:.1f}s")

    if save_path:
        from metalgrad.finetune.lora import save_lora
        save_lora(model, save_path)
        print(f"Saved → {save_path}")

    return global_step
