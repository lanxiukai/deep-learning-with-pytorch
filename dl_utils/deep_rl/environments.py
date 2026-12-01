"""Cart-pole dynamics for deep reinforcement learning experiments."""

from math import pi
from numbers import Integral

import numpy as np


class CartPole:
    """Balance a pole with the standard CartPole-v1 dynamics.

    Observations contain cart position, cart velocity, pole angle in radians,
    and pole angular velocity. Actions 0 and 1 push left and right. Each step
    earns 1, including a physical failure. The time limit is a truncation.
    Call reset after either episode-ending flag.
    """

    env_id = "CartPole-v1"
    default_max_episode_steps = 500
    observation_dim = 4
    num_actions = 2

    _gravity = 9.8
    _cart_mass = 1.0
    _pole_mass = 0.1
    _half_pole_length = 0.5
    _force_magnitude = 10.0
    _time_step = 0.02
    _position_limit = 2.4
    _angle_limit = pi / 15  # 12 degrees

    def __init__(self, max_episode_steps=default_max_episode_steps):
        if not isinstance(max_episode_steps, Integral) or max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be a positive integer")
        self.max_episode_steps = int(max_episode_steps)
        self._rng = np.random.default_rng()
        self._state = None
        self._steps = 0

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self._rng.uniform(-0.05, 0.05, size=self.observation_dim)
        self._steps = 0
        return self._state.astype(np.float32)

    def step(self, action):
        if not isinstance(action, Integral) or action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        if self._state is None:
            raise RuntimeError("call reset before stepping the environment")

        position, velocity, angle, angular_velocity = self._state
        force = self._force_magnitude if action == 1 else -self._force_magnitude
        total_mass = self._cart_mass + self._pole_mass
        mass_length = self._pole_mass * self._half_pole_length
        sine, cosine = np.sin(angle), np.cos(angle)
        # Preserve the calculation order to reproduce long CartPole-v1 trajectories.
        radial_force_x = mass_length * np.square(angular_velocity) * sine
        drive_acceleration = (force + radial_force_x) / total_mass

        # The factor 4/3 comes from the inertia of a uniform rod about its pivot.
        effective_length = self._half_pole_length * (
            4 / 3 - self._pole_mass * np.square(cosine) / total_mass
        )
        angular_acceleration = (
            self._gravity * sine - drive_acceleration * cosine
        ) / effective_length
        reaction_acceleration = mass_length * angular_acceleration * cosine / total_mass
        cart_acceleration = drive_acceleration - reaction_acceleration

        # Forward Euler advances positions with the velocities before this step.
        position += self._time_step * velocity
        angle += self._time_step * angular_velocity
        self._state[:] = (
            position,
            velocity + self._time_step * cart_acceleration,
            angle,
            angular_velocity + self._time_step * angular_acceleration,
        )
        self._steps += 1
        terminated = bool(
            abs(position) > self._position_limit or abs(angle) > self._angle_limit
        )
        truncated = self._steps >= self.max_episode_steps
        return self._state.astype(np.float32), 1.0, terminated, truncated, {}
