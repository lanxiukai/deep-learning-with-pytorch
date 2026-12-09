"""Short model rollouts and matched SAC training on continuous CartPole."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count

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
    # N = branches, D = observation_dim, A = action_dim.
    # Reserve room for up to horizon transitions per branch.
    model_replay = ReplayBuffer(
        branches * horizon,
        ContinuousCartPole.observation_dim,
        action_dim=len(ContinuousCartPole.action_low),
    )
    # Sample real pre-action observations with replacement, one per branch.
    starts = rng.integers(len(real_replay), size=branches)  # (N,)
    states = real_replay.data["obs"][starts]  # (N, D)

    for _ in range(horizon):
        # B = live branch count. states (B, D) -> actions (B, A).
        actions, _ = actor.sample(torch.as_tensor(states))
        actions = actions.cpu().numpy()
        # Resample a model member for each live branch at every step.
        members = rng.integers(dynamics.num_members, size=len(states))  # (B,)
        next_obs_batch = dynamics.sample(states, actions, members, rng)  # (B, D)
        terminated = ContinuousCartPole.terminated(next_obs_batch)  # (B,)
        # Every transition earns 1, including entry into a terminal state.
        # A nonterminal transition at the horizon can still bootstrap.
        for state, action, next_obs, failed in zip(
            states, actions, next_obs_batch, terminated, strict=True
        ):
            model_replay.add(state, action, 1.0, next_obs, failed)
        states = next_obs_batch[~terminated]  # (B_next, D) live branches for next step
        if not len(states):
            break
    return model_replay


def _sample_batch(
    real_replay, model_replay, real_count, model_count, real_rng, model_rng
):
    """Draw one SAC batch with the requested counts from each replay."""
    # B_real = real_count, B_model = model_count, B = B_real + B_model.
    # obs/next_obs (B, D), actions (B, A), rewards/terminated (B, 1).
    if not real_count:
        return model_replay.sample(model_count, model_rng)
    batch = real_replay.sample(real_count, real_rng)
    if model_count:
        model_batch = model_replay.sample(model_count, model_rng)
        # torch.cat defaults to dim=0. Each field gets real rows then model rows.
        # obs (B_real, D) + (B_model, D) -> (B, D).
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

    The callback receives the real step count and current actor at initialization
    and after each round of updates.
    """
    # B = batch_size, B_real = real_count, B_model = model_count.
    # Use all real samples for SAC or the configured replay split for MBPO.
    real_count = (
        batch_size
        if model_config is None
        else round(batch_size * model_config.real_fraction)
    )
    model_count = batch_size - real_count

    # Separate NumPy streams for warmup, real batches, model fitting,
    # short rollouts, and model batches.
    warmup_rng, real_rng, fit_rng, rollout_rng, model_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
    )
    # Separate Torch streams for real actions, rollout actions, and SAC updates.
    real_action_rng = torch.Generator().manual_seed(seed + 1)
    rollout_action_rng = torch.Generator().manual_seed(seed + 2)
    update_rng = torch.Generator().manual_seed(seed + 3)
    reset_seeds = count(seed * 10000)  # one seed per real environment reset
    initial_critic_batches, initial_actor_updates = (
        agent.critic_batches,
        agent.actor_updates,
    )
    model_steps = 0  # simulated transitions accumulated across rounds

    if on_step is not None:
        on_step(0, agent.actor)
    # One replay slot per budgeted real step, including warmup.
    real_replay = ReplayBuffer(
        real_steps, env.observation_dim, action_dim=len(env.action_low)
    )
    observation = env.reset(next(reset_seeds))  # (D,) initial observation

    def explore(_):
        return sample_uniform_action(env, warmup_rng)

    # Collect warmup_steps real transitions with uniformly sampled actions.
    observation = collect_real_steps(
        env, observation, explore, real_replay, warmup_steps, reset_seeds
    )  # (D,) observation for the next real step

    # step counts real steps already collected. The final round may be shorter.
    for step in range(warmup_steps, real_steps, steps_per_round):
        collected = min(steps_per_round, real_steps - step)
        # Append this round's real transitions using the current actor.
        with _use_torch_rng(real_action_rng):
            observation = collect_real_steps(
                env,
                observation,
                agent.actor.sample_action,
                real_replay,
                collected,
                reset_seeds,
            )

        # MBPO refits on the full real replay and builds a fresh model replay.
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
            model_steps += len(model_replay)

        # Scale the number of SAC updates by this round's real interaction count.
        # Each update draws a fresh batch of B transitions.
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
        if on_step is not None:
            on_step(step + collected, agent.actor)

    # Report data and updates from this training call. Each critic batch updates
    # both online critics.
    return {
        "real_steps": len(real_replay),
        "warmup_steps": warmup_steps,
        "model_steps": model_steps,
        "real_samples_per_batch": real_count,
        "model_samples_per_batch": model_count,
        "critic_batches": agent.critic_batches - initial_critic_batches,
        "actor_updates": agent.actor_updates - initial_actor_updates,
    }
