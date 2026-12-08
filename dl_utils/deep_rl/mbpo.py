"""Short model rollouts and matched SAC training on continuous CartPole."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.sampling import (
    ReplayBuffer,
    collect_real_steps,
    sample_uniform_action,
)


@dataclass(frozen=True)
class ModelReplayConfig:
    """Control the dynamics refit, branch budget and SAC replay mixture."""

    fit_epochs: int
    fit_batch_size: int
    branches: int
    horizon: int
    real_fraction: float

    def __post_init__(self):
        if min(self.fit_epochs, self.fit_batch_size, self.branches, self.horizon) <= 0:
            raise ValueError("dynamics fit and branch budgets must be positive")
        if not 0 <= self.real_fraction <= 1:
            raise ValueError("the real replay fraction must be in [0, 1]")


@contextmanager
def _use_torch_rng(generator):
    """Give the CPU SAC actor and updates independent random streams."""
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(generator.get_state())
        try:
            yield
        finally:
            generator.set_state(torch.random.get_rng_state())


@torch.no_grad()
def generate_model_replay(real_replay, actor, dynamics, rng, *, branches, horizon):
    """Start at real pre-action states and store one step for each live branch."""
    if not len(real_replay) or branches <= 0 or horizon <= 0:
        raise ValueError("model rollouts need real replay and positive branch limits")
    model_replay = ReplayBuffer(
        branches * horizon,
        ContinuousCartPole.observation_dim,
        action_dim=len(ContinuousCartPole.action_low),
    )
    starts = rng.integers(len(real_replay), size=branches)
    states = real_replay.data["obs"][starts]
    for _ in range(horizon):
        actions, _ = actor.sample(torch.as_tensor(states))
        actions = actions.cpu().numpy()
        members = rng.integers(dynamics.num_members, size=len(states))
        successors = dynamics.sample(states, actions, members, rng)
        if not np.isfinite(successors).all():
            raise FloatingPointError("dynamics produced a nonfinite successor")
        terminated = ContinuousCartPole.terminated(successors)
        for state, action, successor, failed in zip(
            states, actions, successors, terminated, strict=True
        ):
            # Physical failure still earns one reward. The branch limit keeps bootstrapping.
            model_replay.add(state, action, 1.0, successor, failed)
        states = successors[~terminated]
        if not len(states):
            break
    return model_replay


def _sample_batch(
    real_replay, model_replay, real_count, model_count, real_rng, model_rng
):
    if not real_count:
        return model_replay.sample(model_count, model_rng)
    batch = real_replay.sample(real_count, real_rng)
    if model_count:
        model_batch = model_replay.sample(model_count, model_rng)
        batch = {
            key: torch.cat((values, model_batch[key])) for key, values in batch.items()
        }
    return batch


def train_sac(
    env,
    agent,
    *,
    seed,
    real_steps,
    warmup_steps,
    steps_per_round,
    updates_per_real_step,
    batch_size,
    dynamics=None,
    model_config: ModelReplayConfig | None = None,
    on_step=None,
):
    """Collect real data and train SAC, optionally rebuilding model replay each round.

    The callback receives the real step count and current actor at initialization,
    after warm-up and after each round. Its time is excluded from the training budget.
    """
    if not 0 <= warmup_steps < real_steps:
        raise ValueError("warm-up must be nonnegative and below the real step budget")
    if min(steps_per_round, updates_per_real_step, batch_size) <= 0:
        raise ValueError("round size, update rate and batch size must be positive")
    if (dynamics is None) != (model_config is None):
        raise ValueError("model replay needs both dynamics and a replay configuration")

    real_count = (
        batch_size
        if model_config is None
        else round(batch_size * model_config.real_fraction)
    )
    model_count = batch_size - real_count

    warmup_rng, real_rng, fit_rng, rollout_rng, model_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
    )
    real_action_rng = torch.Generator().manual_seed(seed + 1)
    rollout_action_rng = torch.Generator().manual_seed(seed + 2)
    update_rng = torch.Generator().manual_seed(seed + 3)
    reset_seeds = count(seed * 10000)
    initial_critic_batches, initial_actor_updates = (
        agent.critic_batches,
        agent.actor_updates,
    )
    model_steps = model_fits = 0

    if on_step is not None:
        on_step(0, agent.actor)
    started = perf_counter()
    real_replay = ReplayBuffer(
        real_steps, env.observation_dim, action_dim=len(env.action_low)
    )
    observation = env.reset(next(reset_seeds))

    def explore(_):
        return sample_uniform_action(env, warmup_rng)

    observation = collect_real_steps(
        env, observation, explore, real_replay, warmup_steps, reset_seeds
    )
    training_seconds = perf_counter() - started
    if on_step is not None and warmup_steps:
        on_step(warmup_steps, agent.actor)

    for step in range(warmup_steps, real_steps, steps_per_round):
        started = perf_counter()
        collected = min(steps_per_round, real_steps - step)
        with _use_torch_rng(real_action_rng):
            observation = collect_real_steps(
                env,
                observation,
                agent.actor.sample_action,
                real_replay,
                collected,
                reset_seeds,
            )
        model_replay = None
        if dynamics is not None and model_config is not None:
            with _use_torch_rng(rollout_action_rng):
                dynamics.fit(
                    real_replay,
                    fit_rng,
                    epochs=model_config.fit_epochs,
                    batch_size=model_config.fit_batch_size,
                )
                model_replay = generate_model_replay(
                    real_replay,
                    agent.actor,
                    dynamics,
                    rollout_rng,
                    branches=model_config.branches,
                    horizon=model_config.horizon,
                )
            model_fits += 1
            model_steps += len(model_replay)
        with _use_torch_rng(update_rng):
            for _ in range(collected * updates_per_real_step):
                batch = _sample_batch(
                    real_replay,
                    model_replay,
                    real_count,
                    model_count,
                    real_rng,
                    model_rng,
                )
                agent.update(batch)
        training_seconds += perf_counter() - started
        if on_step is not None:
            on_step(step + collected, agent.actor)

    critic_batches = agent.critic_batches - initial_critic_batches
    return {
        "seed": seed,
        "real_steps": len(real_replay),
        "warmup_steps": warmup_steps,
        "model_steps": model_steps,
        "model_fits": model_fits,
        "batch_size": batch_size,
        "real_samples_per_batch": real_count,
        "model_samples_per_batch": model_count,
        "critic_batches": critic_batches,
        "critic_network_updates": critic_batches * len(agent.critics),
        "actor_updates": agent.actor_updates - initial_actor_updates,
        "training_seconds": training_seconds,
    }
