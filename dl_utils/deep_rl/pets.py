"""PETS training and receding-horizon CEM planning on continuous CartPole."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import (
    CartPoleTrajectory,
    record_cartpole_trajectory,
)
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
    step_counts = np.zeros(particle_shape, dtype=np.int64)  # (N, K)
    # states (N, K, D), with the same starting observation for every particle.
    states = np.broadcast_to(start_state, (*particle_shape, start_state.size)).copy()

    for t in range(action_sequences.shape[1]):
        # B = number of active particles, indexed by (candidate, particle).
        pairs = np.nonzero(active)  # tuple of two (B,) index arrays
        if not pairs[0].size:
            break
        next_obs = dynamics.sample(
            states[pairs],  # (B, D)
            action_sequences[pairs[0], t],  # (B, A)
            members[pairs],  # (B,)
            rng,
        )  # (B, D)
        # CartPole awards +1 for every transition, including the step into failure.
        step_counts[pairs] += 1
        alive = ~ContinuousCartPole.terminated(next_obs)  # (B,) continuing particles
        # Write predictions back at the same coordinates using the model's dtype.
        states = states.astype(next_obs.dtype, copy=False)
        states[pairs] = next_obs
        active[pairs] = alive

    # With unit rewards, gamma = 1, and v_tail = 0, step counts equal returns.
    return step_counts.mean(axis=1)  # (N,) mean return per candidate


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
    start_state = np.asarray(start_state)  # (D,) current observation

    low, high = map(
        np.asarray, (ContinuousCartPole.action_low, ContinuousCartPole.action_high)
    )  # (A,) each
    shape = (config.horizon, low.size)  # (T, A) [step, action component]
    std = (high - low) / 2  # (A,) half-range, broadcast across steps
    mean = np.broadcast_to((low + high) / 2, shape)  # (T, A) action midpoints

    for _ in range(config.iterations):
        # N = config.candidates. Sample action_sequences (N, T, A).
        action_sequences = rng.normal(mean, std, size=(config.candidates, *shape))
        # Clip each action component in place to its bounds.
        np.clip(action_sequences, low, high, out=action_sequences)
        scores = _score_sequences(
            start_state, action_sequences, dynamics, rng, config.particles
        )  # (N,) mean particle return per candidate
        # N_elite = config.elites. Take the highest scores, with stable ties.
        elite_indices = np.argsort(-scores, kind="stable")[: config.elites]
        elites = action_sequences[elite_indices]  # (N_elite, T, A)
        # Fit (T, A) parameters across elites and keep a minimum sampling spread.
        mean = elites.mean(axis=0)
        std = np.maximum(np.sqrt(elites.var(axis=0)), config.min_std)

    return mean  # (T, A) final mean action sequence


def train_pets(
    env,
    model,
    reset_seeds,
    *,
    cem,
    warmup_steps,
    num_rounds,
    steps_per_round,
    fit_epochs,
    batch_size,
    exploration_rng,
    fit_rng,
    planning_rng,
    on_fit=None,
):
    """Fit the ensemble on real data and return its MPC planner."""
    # C = total real steps. Keep warmup and planned transitions in one buffer.
    # obs/next_obs (C, D), actions (C, A), rewards/terminated (C, 1).
    action_dim = len(env.action_low)  # A
    # warmup_steps = real steps collected with uniform random actions.
    # num_rounds = rounds of MPC collection followed by model refitting.
    # steps_per_round = real environment steps collected in each such round.
    replay = ReplayBuffer(
        warmup_steps + num_rounds * steps_per_round,
        env.observation_dim,
        action_dim=action_dim,
    )

    # Bind the model and CEM settings. Each caller supplies a planning RNG.
    def plan(state, rng):
        return cem_plan(state, model, rng, config=cem)  # (D,) -> (T, A)

    def training_action(state):
        return plan(state, planning_rng)[0]  # (A,) first action for the real step

    # Collect warmup transitions with uniform actions from a seeded reset.
    observation = collect_real_steps(
        env,
        env.reset(next(reset_seeds)),
        lambda _: sample_uniform_action(env, exploration_rng),
        replay,
        warmup_steps,
        reset_seeds,
    )  # (D,) observation for the next decision
    # Fit on the warmup data before the first model-based collection round.
    model.fit(replay, fit_rng, epochs=fit_epochs, batch_size=batch_size)
    if on_fit is not None:
        on_fit()

    # Each round collects steps_per_round real transitions, replanning with the
    # current model at each step, then refits on the full accumulated replay.
    for _ in range(num_rounds):
        observation = collect_real_steps(
            env, observation, training_action, replay, steps_per_round, reset_seeds
        )
        model.fit(replay, fit_rng, epochs=fit_epochs, batch_size=batch_size)
        if on_fit is not None:
            on_fit()
    return plan


def evaluate_planner(
    plan: Callable[[NDArray, np.random.Generator], NDArray],
    seeds: Iterable[int],
    *,
    seed: int,
    env_factory: Callable[[], ContinuousCartPole] = ContinuousCartPole,
) -> list[float]:
    """Measure returns with independent real environment and planner seeds."""
    return [
        trajectory.total_return
        for trajectory in evaluate_planner_trajectories(
            plan, seeds, seed=seed, env_factory=env_factory
        )
    ]


def evaluate_planner_trajectories(
    plan: Callable[[NDArray, np.random.Generator], NDArray],
    seeds: Iterable[int],
    *,
    seed: int,
    env_factory: Callable[[], ContinuousCartPole] = ContinuousCartPole,
) -> Iterator[CartPoleTrajectory]:
    """Capture each real evaluation episode while replanning at every step."""
    for episode_seed in seeds:
        episode_seed = int(episode_seed)
        rng = np.random.default_rng([seed, episode_seed])

        def decide(state, rng=rng):
            return plan(state, rng)[0]

        yield record_cartpole_trajectory(env_factory(), decide, episode_seed)
