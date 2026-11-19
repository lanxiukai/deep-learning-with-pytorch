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
        return (
            1.0
            - 0.5 * (next_observations[..., :2] ** 2).sum(axis=-1)
            - 0.05 * (next_observations[..., 2:] ** 2).sum(axis=-1)
            - 0.02 * (actions**2).sum(axis=-1)
        )

    def termination_fn(self, observations):
        observations = np.asarray(observations)
        return (np.abs(observations[..., :2]) > 3).any(axis=-1)

    def expert(self, observations):
        observations = np.asarray(observations)
        position, velocity = observations[..., :2], observations[..., 2:]
        return np.clip(
            -2 * position - 1.2 * velocity - 0.25 * np.sin(position),
            self.action_low,
            self.action_high,
        ).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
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
