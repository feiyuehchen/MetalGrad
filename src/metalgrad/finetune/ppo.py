"""Proximal Policy Optimization (PPO) trainer.

Components:
  - Value head on top of the LM's last hidden state
  - GAE (Generalized Advantage Estimation)
  - PPO clipped objective with value loss and entropy bonus
  - Rollout buffer with memory cap
  - Heuristic and learned reward functions
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.utils

from metalgrad.ops import cross_entropy_per_token, clip_grad_norm, adamw_step
from metalgrad.finetune.memory import clear_cache, get_memory_mb


@dataclass
class PPOConfig:
    lr: float = 1e-5
    epochs_per_rollout: int = 4
    batch_size: int = 1
    clip_eps: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    kl_target: float = 6.0
    rollout_size: int = 64
    rollout_buffer_mb: int = 512
    max_gen_len: int = 128
    num_rollout_rounds: int = 10
    log_every: int = 1
    eos_token_id: int | None = None  # set from tokenizer.eos_token_id; None = no early stop


class ValueHead(nn.Module):
    """Scalar value prediction from the LM's last hidden state."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.head = nn.Linear(hidden_size, 1)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return self.head(hidden_states).squeeze(-1)


def compute_gae(
    rewards: list[float],
    values: list[float],
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    """Generalized Advantage Estimation.

    Args:
        rewards: list of per-step rewards (len T).
        values: list of per-step values (len T+1, last is bootstrap).

    Returns:
        (advantages, returns) each of length T.
    """
    T = len(rewards)
    advantages = [0.0] * T
    gae = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    returns = [advantages[t] + values[t] for t in range(T)]
    return advantages, returns


def ppo_clip_loss(
    log_probs_new: mx.array,
    log_probs_old: mx.array,
    advantages: mx.array,
    clip_eps: float = 0.2,
) -> mx.array:
    """PPO clipped surrogate loss."""
    ratio = mx.exp(log_probs_new - log_probs_old)
    clipped = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * advantages
    surr2 = clipped * advantages
    return -mx.mean(mx.minimum(surr1, surr2))


def heuristic_reward(response_tokens: list[int], prompt_tokens: list[int]) -> float:
    """Simple heuristic reward for PPO pipeline validation.

    Rewards longer, diverse responses. Not meant for real training.
    """
    response_len = len(response_tokens)
    unique_ratio = len(set(response_tokens)) / max(response_len, 1)
    length_reward = min(response_len / 50.0, 1.0)
    diversity_reward = unique_ratio
    return 0.5 * length_reward + 0.5 * diversity_reward


@dataclass
class RolloutSample:
    prompt_ids: mx.array
    response_ids: mx.array
    full_ids: mx.array
    full_labels: mx.array
    old_log_probs: mx.array
    values: mx.array
    rewards: list[float] = field(default_factory=list)
    advantages: mx.array | None = None
    returns: mx.array | None = None


def generate_response(
    model: nn.Module,
    prompt_ids: mx.array,
    max_len: int = 128,
    temperature: float = 1.0,
    eos_token_id: int | None = None,
) -> list[int]:
    """Autoregressive sampling from the model.

    ``eos_token_id`` must come from the tokenizer/config; pass ``None`` to
    disable early stopping (a hardcoded id would silently never match for
    models whose EOS differs, e.g. Qwen/Llama).
    """
    tokens = prompt_ids.tolist() if hasattr(prompt_ids, "tolist") else list(prompt_ids)
    for _ in range(max_len):
        input_ids = mx.array([tokens], dtype=mx.int32)
        logits = model(input_ids)
        mx.eval(logits)
        next_logits = logits[0, -1, :]
        if temperature > 0:
            probs = mx.softmax(next_logits / temperature)
            next_token = int(mx.random.categorical(mx.log(probs + 1e-10)))
        else:
            next_token = int(mx.argmax(next_logits))
        tokens.append(next_token)
        if eos_token_id is not None and next_token == eos_token_id:
            break
    return tokens[len(prompt_ids):]


def collect_rollout(
    model: nn.Module,
    value_head: ValueHead,
    prompts: list[mx.array],
    reward_fn: Callable,
    cfg: PPOConfig,
) -> list[RolloutSample]:
    """Collect rollout samples: generate responses and compute values/log-probs."""
    rollout = []
    for prompt_ids in prompts[:cfg.rollout_size]:
        response_tokens = generate_response(
            model, prompt_ids, max_len=cfg.max_gen_len, eos_token_id=cfg.eos_token_id)
        if len(response_tokens) < 2:
            continue

        full_tokens = prompt_ids.tolist() + response_tokens
        full_ids = mx.array([full_tokens[:-1]], dtype=mx.int32)
        full_labels = mx.array([full_tokens[1:]], dtype=mx.int32)

        # one trunk pass: logits and value-head input both come from `hidden`
        hidden = model.hidden_states(full_ids)
        logits = model.logits_from_hidden(hidden)
        B, T, V = logits.shape
        per_token_loss = cross_entropy_per_token(
            logits.reshape(B * T, V), full_labels.reshape(B * T))
        old_log_probs = -per_token_loss.reshape(B, T)

        values = value_head(hidden).squeeze(0)
        mx.eval(old_log_probs, values)

        prompt_len = len(prompt_ids)
        response_len = len(response_tokens)
        reward = reward_fn(response_tokens, prompt_ids.tolist())
        per_step_rewards = [0.0] * (T - 1) + [reward]
        per_step_rewards = per_step_rewards[-response_len:]

        val_list = values.tolist()
        val_list = val_list[-response_len:] + [0.0]

        advantages, returns = compute_gae(
            per_step_rewards, val_list, cfg.gamma, cfg.gae_lambda)

        sample = RolloutSample(
            prompt_ids=prompt_ids,
            response_ids=mx.array(response_tokens, dtype=mx.int32),
            full_ids=full_ids.squeeze(0),
            full_labels=full_labels.squeeze(0),
            old_log_probs=old_log_probs.squeeze(0)[-response_len:],
            values=values.squeeze(0) if values.ndim > 1 else values,
            rewards=per_step_rewards,
            advantages=mx.array(advantages, dtype=mx.float32),
            returns=mx.array(returns, dtype=mx.float32),
        )
        rollout.append(sample)

    return rollout


def _adamw_apply(trainable, grads_tree, opt_state, *, lr, weight_decay, step, max_grad_norm):
    """Clip grads and apply one AdamW step per parameter.

    Returns (updates, new_opt_state). ``trainable`` and ``opt_state`` must be in
    the same order as tree_flatten(grads_tree) (both derive from the same module).
    """
    grad_list = [v for _, v in mlx.utils.tree_flatten(grads_tree)]
    _, clipped = clip_grad_norm(grad_list, max_grad_norm)
    updates, new_state = [], []
    for (name, param), grad, (sn, m, v) in zip(trainable, clipped, opt_state):
        new_p, new_m, new_v = adamw_step(
            param, grad, m, v, lr=lr, weight_decay=weight_decay, step=step)
        updates.append((name, new_p))
        new_state.append((sn, new_m, new_v))
    return updates, new_state


def train_ppo(
    model: nn.Module,
    value_head: ValueHead,
    prompts: list[mx.array],
    reward_fn: Callable = heuristic_reward,
    cfg: PPOConfig | None = None,
    save_path: str | None = None,
):
    """Run PPO training loop.

    Args:
        model: CausalLM with LoRA applied.
        value_head: ValueHead module (trainable).
        prompts: list of tokenized prompts.
        reward_fn: callable(response_tokens, prompt_tokens) → float.
        cfg: PPO config.
        save_path: path to save LoRA weights.
    """
    if cfg is None:
        cfg = PPOConfig()

    model_trainable = list(mlx.utils.tree_flatten(model.trainable_parameters()))
    vh_trainable = list(mlx.utils.tree_flatten(value_head.trainable_parameters()))
    opt_state_model = [(n, mx.zeros_like(p), mx.zeros_like(p)) for n, p in model_trainable]
    opt_state_vh = [(n, mx.zeros_like(p), mx.zeros_like(p)) for n, p in vh_trainable]

    total_rounds = cfg.num_rollout_rounds
    print(f"PPO: {len(prompts)} prompts, {total_rounds} rounds, "
          f"rollout_size={cfg.rollout_size}, lr={cfg.lr}")

    global_step = 0
    t0 = time.time()

    for round_idx in range(total_rounds):
        rollout = collect_rollout(model, value_head, prompts, reward_fn, cfg)
        if not rollout:
            print(f"  round {round_idx}: empty rollout, skipping")
            continue

        avg_reward = sum(sum(s.rewards) for s in rollout) / len(rollout)
        avg_response_len = sum(len(s.response_ids) for s in rollout) / len(rollout)

        for ppo_epoch in range(cfg.epochs_per_rollout):
            for sample in rollout:
                full_ids = sample.full_ids[None]
                full_labels = sample.full_labels[None]
                response_len = len(sample.response_ids)

                def loss_fn():
                    # single trunk pass feeds both the policy logits and the value head
                    hidden = model.hidden_states(full_ids)
                    logits = model.logits_from_hidden(hidden)
                    B, T, V = logits.shape
                    per_tok = cross_entropy_per_token(
                        logits.reshape(B * T, V), full_labels.reshape(B * T))
                    new_log_probs = -per_tok.reshape(B, T)[:, -response_len:]

                    new_values = value_head(hidden)[:, -response_len:]

                    policy_loss = ppo_clip_loss(
                        new_log_probs.squeeze(0), sample.old_log_probs,
                        sample.advantages, cfg.clip_eps)
                    value_loss = mx.mean((new_values.squeeze(0) - sample.returns) ** 2)

                    return policy_loss + cfg.vf_coef * value_loss

                # differentiate w.r.t. BOTH the model and the value head so the
                # critic actually trains (mirrors nn.value_and_grad for two modules)
                def forward(model_params, vh_params):
                    model.update(model_params)
                    value_head.update(vh_params)
                    return loss_fn()

                loss_val, (grads_model, grads_vh) = mx.value_and_grad(
                    forward, argnums=(0, 1)
                )(model.trainable_parameters(), value_head.trainable_parameters())

                global_step += 1

                model_trainable = list(mlx.utils.tree_flatten(model.trainable_parameters()))
                model_updates, opt_state_model = _adamw_apply(
                    model_trainable, grads_model, opt_state_model,
                    lr=cfg.lr, weight_decay=cfg.weight_decay, step=global_step,
                    max_grad_norm=cfg.max_grad_norm)
                model.load_weights(model_updates, strict=False)

                vh_trainable = list(mlx.utils.tree_flatten(value_head.trainable_parameters()))
                vh_updates, opt_state_vh = _adamw_apply(
                    vh_trainable, grads_vh, opt_state_vh,
                    lr=cfg.lr, weight_decay=cfg.weight_decay, step=global_step,
                    max_grad_norm=cfg.max_grad_norm)
                value_head.load_weights(vh_updates, strict=False)

                mx.eval(loss_val,
                        *[p for _, p in model_updates],
                        *[p for _, p in vh_updates])

        if round_idx % cfg.log_every == 0:
            mem = get_memory_mb()
            print(f"  round {round_idx+1}/{total_rounds} | "
                  f"reward {avg_reward:.3f} | resp_len {avg_response_len:.0f} | "
                  f"steps {global_step} | "
                  f"metal {mem['metal_active_mb']:.0f}MB")
        clear_cache()

    elapsed = time.time() - t0
    print(f"PPO done: {global_step} steps in {elapsed:.1f}s")

    if save_path:
        from metalgrad.finetune.lora import save_lora
        save_lora(model, save_path)

    return global_step
