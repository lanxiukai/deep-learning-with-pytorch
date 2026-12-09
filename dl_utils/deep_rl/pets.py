"""PETS training and receding-horizon CEM planning on continuous CartPole."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import evaluate_policy
from dl_utils.deep_rl.sampling import (
    ReplayBuffer,
    collect_real_steps,
    sample_uniform_action,
)


@dataclass(frozen=True)
class CEMConfig:
    """Search settings with an exploration floor in normalized action units."""

    horizon: int
    candidates: int
    elites: int
    iterations: int
    particles: int = 1
    min_std: float = 0.05


def _score_sequences(start_state, action_sequences, dynamics, rng, particles):
    """Score each candidate by its mean undiscounted return over TS∞ particles."""
    # start_state (D,), action_sequences (N, T, A) [candidate, step, action].
    # Particle arrays (N, K) [candidate, particle within that candidate].
    particle_shape = (len(action_sequences), particles)
    active = np.ones(particle_shape, dtype=bool)
    # TS_infinite draws one fixed model member for each particle.
    members = rng.integers(dynamics.num_members, size=particle_shape)
    steps = np.zeros(particle_shape, dtype=np.int64)
    # states (N, K, D), with the same starting observation for every particle.
    states = np.broadcast_to(start_state, (*particle_shape, start_state.size)).copy()

    for t in range(action_sequences.shape[1]):
        # B = number of active particles. Select their (candidate, particle) pairs.
        candidate_indices, particle_indices = np.nonzero(active)  # (B,) each
        if not candidate_indices.size:
            break
        next_obs = dynamics.sample(
            states[candidate_indices, particle_indices],  # (B, D)
            action_sequences[candidate_indices, t],  # (B, A)
            members[candidate_indices, particle_indices],  # (B,)
            rng,
        )  # (B, D)
        # CartPole awards +1 for every transition, including the step into failure.
        steps[candidate_indices, particle_indices] += 1
        alive = ~ContinuousCartPole.terminated(next_obs)  # (B,) continuing particles
        # Write predictions back at the same coordinates using the model's dtype.
        states = states.astype(next_obs.dtype, copy=False)
        states[candidate_indices, particle_indices] = next_obs
        active[candidate_indices, particle_indices] = alive

    return steps.mean(axis=1)  # (N,) mean return per candidate


def cem_plan(
    start_state: NDArray,
    dynamics,
    rng: np.random.Generator,
    *,
    config: CEMConfig,
) -> NDArray:
    """Search from the current state and return the final mean action sequence.

    Each round clips diagonal Gaussian samples to the action bounds. Elite
    means and population variances are fitted independently at each time and
    action coordinate. Each particle keeps one ensemble member (TS∞) and
    samples a next observation at each step. Rollouts stop at physical failure
    or the search horizon.
    """
    start_state = np.asarray(start_state)

    low, high = map(
        np.asarray, (ContinuousCartPole.action_low, ContinuousCartPole.action_high)
    )
    shape = (config.horizon, low.size)
    std = (high - low) / 2
    mean = np.broadcast_to((low + high) / 2, shape)

    for _ in range(config.iterations):
        action_sequences = rng.normal(mean, std, size=(config.candidates, *shape))
        np.clip(action_sequences, low, high, out=action_sequences)
        scores = _score_sequences(
            start_state, action_sequences, dynamics, rng, config.particles
        )
        elite_indices = np.argsort(-scores, kind="stable")[: config.elites]
        elites = action_sequences[elite_indices]
        mean = elites.mean(axis=0)
        std = np.maximum(np.sqrt(elites.var(axis=0)), config.min_std)

    return mean


def train_pets(
    env,
    model,
    reset_seeds,
    *,
    cem,
    initial_steps,
    collection_rounds,
    steps_per_round,
    fit_epochs,
    batch_size,
    exploration_rng,
    fit_rng,
    planning_rng,
):
    """Fit the ensemble on real data and return its MPC planner."""
    action_dim = len(env.action_low)
    replay = ReplayBuffer(
        initial_steps + collection_rounds * steps_per_round,
        env.observation_dim,
        action_dim=action_dim,
    )

    def plan(state, rng):
        return cem_plan(state, model, rng, config=cem)

    def training_action(state):
        return plan(state, planning_rng)[0]

    observation = collect_real_steps(
        env,
        env.reset(next(reset_seeds)),
        lambda _: sample_uniform_action(env, exploration_rng),
        replay,
        initial_steps,
        reset_seeds,
    )
    model.fit(replay, fit_rng, epochs=fit_epochs, batch_size=batch_size)
    for _ in range(collection_rounds):
        observation = collect_real_steps(
            env, observation, training_action, replay, steps_per_round, reset_seeds
        )
        model.fit(replay, fit_rng, epochs=fit_epochs, batch_size=batch_size)
    return plan


def evaluate_planner(
    plan: Callable[[NDArray, np.random.Generator], NDArray],
    seeds: Iterable[int],
    *,
    seed: int,
    env_factory: Callable[[], ContinuousCartPole] = ContinuousCartPole,
) -> list[float]:
    """Measure returns with independent real environment and planner seeds."""
    returns = []
    for episode_seed in seeds:
        episode_seed = int(episode_seed)
        rng = np.random.default_rng([seed, episode_seed])

        def decide(state, rng=rng):
            return plan(state, rng)[0]

        stats = evaluate_policy(env_factory, decide, (episode_seed,))
        returns.append(float(stats["returns"][0]))
    return returns
