"""Cross-entropy search for finite-horizon CartPole control."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from time import perf_counter
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from dl_utils.deep_rl.environments import ContinuousCartPole


class BatchDynamics(Protocol):
    """Sample successors from selected members of a dynamics model."""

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


class KnownCartPoleDynamics:
    """Use the physical transition as a single deterministic model member."""

    num_members = 1

    @staticmethod
    def sample(states, actions, _member_indices, _rng):
        return ContinuousCartPole.predict_next(states, actions)


@dataclass(frozen=True)
class CEMConfig:
    """Search settings with an exploration floor in normalized action units."""

    horizon: int
    candidates: int
    elites: int
    iterations: int
    particles: int = 1
    gamma: float = 1.0
    min_std: float = 0.05

    def __post_init__(self):
        for name in ("horizon", "candidates", "elites", "iterations", "particles"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.elites > self.candidates:
            raise ValueError("elites must not exceed candidates")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not np.isfinite(self.min_std) or self.min_std <= 0:
            raise ValueError("min_std must be finite and positive")

    @property
    def max_model_steps(self) -> int:
        return self.iterations * self.candidates * self.horizon * self.particles


@dataclass(frozen=True)
class PlanResult:
    sequence: NDArray  # (H, A), the final CEM mean in normalized force units.
    model_steps: int  # Total individual particle advances during search.

    @property
    def action(self) -> NDArray:
        return self.sequence[0]


def _score_sequences(state, sequences, dynamics, rng, particles, discounts):
    """Average particle returns for each candidate, with zero tail value."""
    # Flat particle i belongs to candidate i // particles. Keep the original
    # indices when removing terminated particles so member identities stay fixed.
    count = len(sequences) * particles
    active = np.arange(count)
    members = rng.integers(dynamics.num_members, size=count)
    states = np.broadcast_to(state, (count, state.size)).copy()
    returns = np.zeros(count)
    model_steps = 0
    for actions, discount in zip(sequences.swapaxes(0, 1), discounts, strict=True):
        if not active.size:
            break
        states = dynamics.sample(
            states, actions[active // particles], members[active], rng
        )
        if not np.isfinite(states).all():
            raise FloatingPointError("the dynamics model produced nonfinite successors")
        # Count +1 for every advance, including the transition into failure.
        returns[active] += discount
        model_steps += active.size
        alive = ~ContinuousCartPole.terminated(states)
        active = active[alive]
        states = states[alive]

    return returns.reshape(len(sequences), particles).mean(axis=1), model_steps


def cem_plan(
    state: NDArray,
    dynamics: BatchDynamics,
    rng: np.random.Generator,
    *,
    config: CEMConfig,
) -> PlanResult:
    """Search from the current state and return the final mean action sequence.

    Each round clips diagonal Gaussian samples to the action bounds. Elite
    means and population variances are fitted independently at each time and
    action coordinate. Each particle keeps one ensemble member (TS∞) and
    draws a new successor at each step. Rollouts stop at physical failure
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

    discounts = config.gamma ** np.arange(config.horizon)
    model_steps = 0
    for _ in range(config.iterations):
        sequences = rng.normal(mean, std, size=(config.candidates, *shape))
        np.clip(sequences, low, high, out=sequences)
        scores, steps = _score_sequences(
            state, sequences, dynamics, rng, config.particles, discounts
        )
        model_steps += steps
        elite_indices = np.argsort(-scores, kind="stable")[: config.elites]
        elites = sequences[elite_indices]
        mean = elites.mean(axis=0)
        std = np.maximum(np.sqrt(elites.var(axis=0)), config.min_std)

    return PlanResult(mean, model_steps)


def evaluate_planner(
    plan: Callable[[NDArray, np.random.Generator], PlanResult],
    seeds: Iterable[int],
    *,
    seed: int,
    max_episode_steps: int = ContinuousCartPole.default_max_episode_steps,
    gamma: float = 1.0,
) -> list[dict]:
    """Measure returns and planning costs on independently seeded real episodes.

    Each record sums particle advances and decision time over an episode.
    """
    from dl_utils.deep_rl.experiment_support import evaluate_policy

    records = []
    env_factory = partial(ContinuousCartPole, max_episode_steps=max_episode_steps)
    for episode_seed in seeds:
        episode_seed = int(episode_seed)
        rng = np.random.default_rng([seed, episode_seed])
        model_steps, decision_seconds = 0, 0.0

        def decide(state, rng=rng):
            nonlocal model_steps, decision_seconds
            started = perf_counter()
            result = plan(state, rng)
            action = result.action
            decision_seconds += perf_counter() - started
            model_steps += result.model_steps
            return action

        stats = evaluate_policy(env_factory, decide, (episode_seed,), gamma=gamma)
        records.append(
            {
                "seed": episode_seed,
                "return": float(stats["returns"][0]),
                "discounted_return": float(stats["discounted_returns"][0]),
                "steps": int(stats["lengths"][0]),
                "terminated": bool(stats["terminated"][0]),
                "truncated": bool(stats["truncated"][0]),
                "model_steps": model_steps,
                "decision_seconds": decision_seconds,
            }
        )
    return records
