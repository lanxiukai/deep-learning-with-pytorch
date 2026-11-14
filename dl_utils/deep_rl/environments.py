"""Small validated control tasks with real successors and explicit endings.

reset(seed) returns one float32 observation. step(action) never auto-resets and
returns (observation, reward, terminated, truncated, info). No global RNG is used.
"""

import numpy as np


class ContinuousControl:
    """Two nonlinear position/velocity axes with asymmetric force bounds.

    Observation: [position_x, position_y, velocity_x, velocity_y]. The task is
    continuing; horizon is an external sampling cutoff. Failure |position|>3
    truly terminates. Reward and termination functions also accept batches.
    """

    discrete = False
    observation_dim = 4

    def __init__(
        self, horizon=60, action_low=(-1.0, -0.5), action_high=(1.5, 1.0), dt=0.1
    ):
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        if (
            self.action_low.shape != (2,)
            or self.action_high.shape != (2,)
            or not np.isfinite(self.action_low).all()
            or not np.isfinite(self.action_high).all()
            or np.any(self.action_high <= self.action_low)
        ):
            raise ValueError("Use two finite, strictly ordered action bounds.")
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, int)
            or horizon < 1
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("horizon must be positive and dt finite and positive.")
        self.action_dim = 2
        self.horizon, self.dt = horizon, dt
        self._rng = np.random.default_rng()
        self._state = np.zeros(4, dtype=np.float32)
        self._steps, self._finished = 0, True

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = np.concatenate(
            (self._rng.uniform(-0.8, 0.8, 2), self._rng.uniform(-0.2, 0.2, 2))
        ).astype(np.float32)
        self._steps, self._finished = 0, False
        return self._state.copy()

    def _validate(self, observations, actions):
        observations, actions = np.asarray(observations), np.asarray(actions)
        if (
            observations.shape[-1:] != (4,)
            or actions.shape[-1:] != (2,)
            or observations.shape[:-1] != actions.shape[:-1]
            or not np.isfinite(observations).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(
                "Expected finite matching [...,4] observations and [...,2] actions."
            )
        if np.any(actions < self.action_low - 1e-6) or np.any(
            actions > self.action_high + 1e-6
        ):
            raise ValueError("Action lies outside the declared bounds.")
        return observations, actions

    def transition_fn(self, observations, actions):
        observations, actions = self._validate(observations, actions)
        position, velocity = observations[..., :2], observations[..., 2:]
        next_velocity = velocity + self.dt * (
            actions + 0.25 * np.sin(position) - 0.15 * velocity
        )
        next_position = position + self.dt * next_velocity
        return np.concatenate((next_position, next_velocity), axis=-1).astype(
            np.float32
        )

    def reward_fn(self, observations, actions, next_observations):
        _, actions = self._validate(observations, actions)
        next_observations = np.asarray(next_observations)
        if (
            next_observations.shape != np.asarray(observations).shape
            or not np.isfinite(next_observations).all()
        ):
            raise ValueError("next_observations must match the finite input shape.")
        return (
            1.0
            - 0.5 * (next_observations[..., :2] ** 2).sum(axis=-1)
            - 0.05 * (next_observations[..., 2:] ** 2).sum(axis=-1)
            - 0.02 * (actions**2).sum(axis=-1)
        )

    def termination_fn(self, observations):
        observations = np.asarray(observations)
        if observations.shape[-1:] != (4,) or not np.isfinite(observations).all():
            raise ValueError("Expected finite [...,4] observations.")
        return (np.abs(observations[..., :2]) > 3).any(axis=-1)

    def expert(self, observations):
        observations = np.asarray(observations)
        if observations.shape[-1:] != (4,) or not np.isfinite(observations).all():
            raise ValueError("Expected finite [...,4] observations.")
        position, velocity = observations[..., :2], observations[..., 2:]
        return np.clip(
            -2 * position - 1.2 * velocity - 0.25 * np.sin(position),
            self.action_low,
            self.action_high,
        ).astype(np.float32)

    def step(self, action):
        if self._finished:
            raise RuntimeError("reset() is required before another step.")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,):
            raise ValueError("One environment action must have shape (2,).")
        old_state = self._state
        self._state = self.transition_fn(old_state, action)
        reward = float(self.reward_fn(old_state, action, self._state))
        self._steps += 1
        terminated = bool(self.termination_fn(self._state))
        truncated = self._steps >= self.horizon and not terminated
        self._finished = terminated or truncated
        return self._state.copy(), reward, terminated, truncated, {"steps": self._steps}


class DiscreteBalance:
    """Finite-horizon force control: three actions and a Markov time feature.

    Observation is [position, velocity, remaining_task_fraction]. Failure or
    task horizon truly terminates. Optional cutoff is an earlier external cap.
    """

    discrete = True
    observation_dim = 3
    num_actions = 3

    def __init__(self, horizon=80, cutoff=None):
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer.")
        if cutoff is not None and (
            not isinstance(cutoff, int) or not 0 < cutoff < horizon
        ):
            raise ValueError("cutoff must be an earlier positive sampling limit.")
        self.horizon, self.cutoff = horizon, cutoff
        self._rng = np.random.default_rng()
        self._state = np.zeros(2)
        self._steps, self._finished = 0, True

    def _observation(self):
        return np.array(
            [*self._state, max(0, 1 - self._steps / self.horizon)], dtype=np.float32
        )

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = np.array([self._rng.uniform(-1, 1), self._rng.uniform(-0.2, 0.2)])
        self._steps, self._finished = 0, False
        return self._observation()

    def expert(self, observation):
        x, velocity = np.asarray(observation)[..., 0], np.asarray(observation)[..., 1]
        return np.where(
            2 * x + velocity > 0.2, 0, np.where(2 * x + velocity < -0.2, 2, 1)
        )

    def step(self, action):
        if self._finished:
            raise RuntimeError("reset() is required before another step.")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 3:
            raise ValueError("Action must be an integer in {0,1,2}.")
        x, velocity = self._state
        force = float(action - 1)
        velocity = 0.92 * velocity + 0.15 * (0.25 * x + force)
        x = x + 0.15 * velocity
        self._state = np.array([x, velocity])
        self._steps += 1
        terminated = bool(abs(x) > 2.5 or self._steps >= self.horizon)
        truncated = bool(
            self.cutoff is not None and self._steps >= self.cutoff and not terminated
        )
        self._finished = terminated or truncated
        reward = 1 - 0.15 * x * x - 0.02 * velocity * velocity - 0.005 * force * force
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            {"steps": self._steps, "failure": abs(x) > 2.5},
        )


class CueMemory:
    """Remember the reset cue until a delayed final decision.

    Observation: [cue visible only at reset, elapsed fraction, decision flag,
    independent distractor]. Actions 0/1 have no effect before the decision.
    At the decision, matching the hidden bit pays +1, otherwise -1, and truly
    terminates. An optional earlier external cutoff truncates with reward 0.
    Current decision observations have the same law for either hidden bit.
    """

    observation_dim = 4
    num_actions = 2
    discrete = True

    def __init__(self, delay: int = 4, cutoff: int | None = None):
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 2:
            raise ValueError("delay must be an integer of at least two.")
        if cutoff is not None and (not isinstance(cutoff, int) or cutoff < 1):
            raise ValueError("cutoff must be positive or None.")
        self.delay, self.cutoff = delay, cutoff
        self.rng = np.random.default_rng()
        self.done = True
        self.time = 0
        self.cue = 0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cue = int(self.rng.integers(2))
        self.time, self.done = 0, False
        return self._observation()

    def _observation(self):
        return np.array(
            [
                (2 * self.cue - 1) if self.time == 0 else 0,
                self.time / (self.delay + 1),
                float(self.time == self.delay),
                self.rng.uniform(-0.1, 0.1),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished episode.")
        if (
            isinstance(action, bool)
            or not isinstance(action, (int, np.integer))
            or not 0 <= action < 2
        ):
            raise ValueError("action must be integer 0 or 1.")
        decision = self.time == self.delay
        success = decision and action == self.cue
        reward = (1.0 if success else -1.0) if decision else 0.0
        self.time += 1
        terminated = decision
        truncated = (
            not terminated and self.cutoff is not None and self.time >= self.cutoff
        )
        self.done = terminated or truncated
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {"success": bool(success)},
        )
