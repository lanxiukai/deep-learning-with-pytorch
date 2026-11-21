"""Finite-horizon discrete balance with an explicit time feature."""

import numpy as np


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
        self._steps = 0

    def _observation(self):
        return np.array(
            [*self._state, max(0, 1 - self._steps / self.horizon)], dtype=np.float32
        )

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = np.array([self._rng.uniform(-1, 1), self._rng.uniform(-0.2, 0.2)])
        self._steps = 0
        return self._observation()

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
        reward = 1 - 0.15 * x * x - 0.02 * velocity * velocity - 0.005 * force * force
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            {"steps": self._steps, "failure": abs(x) > 2.5},
        )
