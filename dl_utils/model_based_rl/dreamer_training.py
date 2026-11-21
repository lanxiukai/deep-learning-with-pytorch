"""Recurrent world-model learning and imagined behavior updates."""

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.deep_rl.environments import CueMemory
from dl_utils.model_based_rl.dreamer_losses import (
    imagination_losses,
    replay_value_loss,
    world_model_losses,
)


def train_dreamer_episode(
    model,
    optimizer,
    replay,
    generators,
    numpy_generators,
    counters,
    history,
    seed,
    *,
    batch_episodes,
    delay,
    model_config,
    random_prefill_steps,
    updates_per_episode,
):
    """Collect an arrival-aligned episode and update world and imagined behavior."""
    # Real collection always uses encoder + observation RSSM + actor;
    # during prefill only the final sampled action is overridden.
    env = CueMemory(delay)
    observation = env.reset(seed * 1_000_000 + counters["episodes"])
    state = model.rssm.initial(1)
    previous_action = torch.zeros(1, model_config.num_actions)
    episode = {
        "observation": [observation],
        "previous_action": [np.zeros(model_config.num_actions, np.float32)],
        "reward": [0.0],
        "is_first": [True],
        "is_last": [False],
        "is_terminal": [False],
        "truncated": [False],
    }
    first, ended = True, False
    while not ended:
        action, state, previous_action = model.action(
            observation, state, previous_action, first, generators["collection"]
        )
        first = False
        if counters["real_steps"] < random_prefill_steps:
            action = int(
                numpy_generators["warmup_actions"].integers(model_config.num_actions)
            )
            previous_action = F.one_hot(
                torch.tensor([action]), model_config.num_actions
            ).float()
        observation, reward, terminated, truncated, _ = env.step(action)
        ended = terminated or truncated
        for key, value in (
            ("observation", observation),
            ("previous_action", previous_action[0].numpy()),
            ("reward", reward),
            ("is_first", False),
            ("is_last", ended),
            ("is_terminal", terminated),
            ("truncated", truncated),
        ):
            episode[key].append(value)
        counters["real_steps"] += 1
    # This is a genuine environment boundary, never a fabricated MDP terminal.
    replay.add(
        {
            key: np.asarray(
                value,
                dtype=np.float32
                if key in ("observation", "previous_action", "reward")
                else bool,
            )
            for key, value in episode.items()
        }
    )
    counters["episodes"] += 1
    if counters["real_steps"] >= random_prefill_steps:
        for _ in range(updates_per_episode):
            batch = replay.sample(batch_episodes)
            # One parameter snapshot: finish all forward passes before
            # any parameter update. Observe follows the full real past.
            observed = model.observe(batch, generators["training"])
            world = world_model_losses(model, observed, batch)
            imagined = model.imagine(observed, batch["valid"], generators["training"])
            actor_loss, imagined_value_loss, imagined_returns, diagnostics = (
                imagination_losses(model, imagined, update_scale=True)
            )
            replay_loss, _ = replay_value_loss(
                model, observed, batch, imagined_returns[:, 0]
            )
            total = (
                world["observation"]
                + world["reward"]
                + world["continuation"]
                + world["dynamic_kl"]
                + 0.1 * world["representation_kl"]
                + actor_loss
                + imagined_value_loss
                + 0.3 * replay_loss
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            model.update_slow()
            counters["optimizer_updates"] += 1
            if counters["automatic_resume_done"]:
                counters["resumed_optimizer_updates"] += 1
            counters["imagined_transitions"] += (
                int(batch["valid"].sum()) * model_config.imag_length
            )
            counters["replayed_positions"] += int(batch["valid"].sum())
            history.append(
                {
                    "real_steps": counters["real_steps"],
                    "update": counters["optimizer_updates"],
                    **{key: value.detach().item() for key, value in world.items()},
                    "actor": actor_loss.detach().item(),
                    "imagined_value": imagined_value_loss.detach().item(),
                    "replay_value": replay_loss.detach().item(),
                    "total": total.detach().item(),
                    **diagnostics,
                    **optimizer.last_stats,
                }
            )


def evaluate_dreamer(
    model,
    *,
    seed,
    phase,
    count,
    baseline,
    memory_blind,
    delay,
    model_config,
):
    """Frozen real encoder/RSSM/actor evaluation; no replay or learning calls."""
    model.eval()
    generator = torch.Generator().manual_seed(seed + 1000 + phase)
    random_actions = np.random.default_rng(seed + 2000 + phase)
    returns, successes, lengths, actions = [], [], [], []
    for episode in range(count):
        env = CueMemory(delay)
        observation = env.reset(1_000_000_000 + seed * 100_000 + phase * 1000 + episode)
        state = model.rssm.initial(1)
        previous_action = torch.zeros(1, model_config.num_actions)
        first, score, ended, length, success = True, 0.0, False, 0, False
        while not ended:
            if baseline == "random":
                action = int(random_actions.integers(model_config.num_actions))
            elif baseline == "memory_blind":
                # At the decision, current observations contain no cue. A fixed
                # action is a valid 50%-chance memoryless reference, not a PPO.
                action = 0
            else:
                if memory_blind:
                    state, previous_action, first = (
                        model.rssm.initial(1),
                        torch.zeros_like(previous_action),
                        True,
                    )
                action, state, previous_action = model.action(
                    observation, state, previous_action, first, generator
                )
                first = False
            observation, reward, terminated, truncated, info = env.step(action)
            success = bool(info["success"])
            score += reward
            length += 1
            actions.append(action)
            ended = terminated or truncated
        returns.append(score)
        successes.append(success)
        lengths.append(length)
    model.train()
    return {
        "returns": returns,
        "successes": successes,
        "lengths": lengths,
        "actions": actions,
        "environment_steps": sum(lengths),
        "mean_return": float(np.mean(returns)),
        "success_rate": float(np.mean(successes)),
    }
