"""PETS training and receding-horizon CEM planning on continuous CartPole."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import evaluate_policy
from dl_utils.deep_rl.sampling import (
    ReplayBuffer,
    collect_real_steps,
    sample_uniform_action,
)


class BatchDynamics(Protocol):
    """Sample next observations from selected members of a dynamics model."""

    @property
    def num_members(self) -> int: ...

    def sample(
        self,
        states: NDArray,
        actions: NDArray,
        member_indices: NDArray,
        rng: np.random.Generator,
        /,
    ) -> NDArray: ...


@dataclass(frozen=True)
class CEMConfig:
    """Search settings with an exploration floor in normalized action units."""

    horizon: int
    candidates: int
    elites: int
    iterations: int
    particles: int = 1
    min_std: float = 0.05

    def __post_init__(self):
        for name in ("horizon", "candidates", "elites", "iterations", "particles"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.elites > self.candidates:
            raise ValueError("elites must not exceed candidates")
        if not np.isfinite(self.min_std) or self.min_std <= 0:
            raise ValueError("min_std must be finite and positive")


def _score_sequences(state, sequences, dynamics, rng, particles):
    """Score each candidate by its mean undiscounted return over TS∞ particles."""
    count = len(sequences) * particles
    active = np.arange(count)
    # TS_infinite: draw one model per particle. Index by the original particle
    # IDs so survivors keep their model when other particles terminate.
    members = rng.integers(dynamics.num_members, size=count)
    states = np.broadcast_to(state, (count, state.size)).copy()
    steps = np.zeros(count, dtype=np.int64)
    for actions in sequences.swapaxes(0, 1):
        if not active.size:
            break
        states = dynamics.sample(
            states, actions[active // particles], members[active], rng
        )
        if not np.isfinite(states).all():
            raise FloatingPointError("dynamics produced nonfinite next observations")
        # CartPole awards +1 for every transition, including the step into failure.
        steps[active] += 1
        alive = ~ContinuousCartPole.terminated(states)
        active = active[alive]
        states = states[alive]

    return steps.reshape(len(sequences), particles).mean(axis=1)


def cem_plan(
    state: NDArray,
    dynamics: BatchDynamics,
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
    state = np.asarray(state)
    if (
        state.shape != (ContinuousCartPole.observation_dim,)
        or not np.isfinite(state).all()
    ):
        raise ValueError("state must be one finite CartPole observation")
    if ContinuousCartPole.terminated(state):
        raise ValueError("planning requires a nonterminal CartPole state")

    low, high = map(
        np.asarray, (ContinuousCartPole.action_low, ContinuousCartPole.action_high)
    )
    shape = (config.horizon, low.size)
    std = (high - low) / 2
    mean = np.broadcast_to((low + high) / 2, shape)

    for _ in range(config.iterations):
        sequences = rng.normal(mean, std, size=(config.candidates, *shape))
        np.clip(sequences, low, high, out=sequences)
        scores = _score_sequences(state, sequences, dynamics, rng, config.particles)
        elite_indices = np.argsort(-scores, kind="stable")[: config.elites]
        elites = sequences[elite_indices]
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
