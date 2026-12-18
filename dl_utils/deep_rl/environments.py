"""CartPole dynamics and a discrete Gymnasium LunarLander adapter."""

from math import isfinite, pi
from numbers import Integral, Real

import numpy as np


class LunarLander:
    """Expose LunarLander-v3 through the same reset and step interface as CartPole."""

    env_id = "LunarLander-v3"
    observation_dim = 8
    num_actions = 4
    default_max_episode_steps = 1000

    def __init__(
        self, max_episode_steps=default_max_episode_steps, *, render_mode=None
    ):
        # Keep the Box2D dependency optional for the other experiments.
        try:
            import gymnasium as gym
        except ModuleNotFoundError as error:
            error.add_note(
                "Install LunarLander with uv sync --locked --extra lander --inexact"
            )
            raise

        self.env = gym.make(
            self.env_id, max_episode_steps=max_episode_steps, render_mode=render_mode
        )
        self.max_episode_steps = max_episode_steps
        self.time_step = 1 / self.env.metadata["render_fps"]

    def reset(self, seed=None):
        observation, _ = self.env.reset(seed=seed)
        return observation

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return np.asarray(self.env.render())

    def close(self):
        self.env.close()


class _CartPoleDynamics:
    """Integrate a cart and pole given a horizontal force in newtons."""

    default_max_episode_steps = 500
    observation_dim = 4

    _gravity = 9.8
    _cart_mass = 1.0
    _pole_mass = 0.1
    _half_pole_length = 0.5
    _force_magnitude = 10.0
    time_step = 0.02
    position_limit = 2.4
    angle_limit = pi / 15  # 12 degrees
    # Network input multipliers for position, velocity, angle and angular velocity.
    observation_scale = (1 / position_limit, 1.0, 1 / angle_limit, 1.0)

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

    def close(self):
        self._state = None

    @classmethod
    def _integrate_force(cls, state, force, *, pole_accel_noise=0.0):
        """Advance the four state components by one time step."""
        position, velocity, angle, angular_velocity = state
        total_mass = cls._cart_mass + cls._pole_mass
        mass_length = cls._pole_mass * cls._half_pole_length
        sine, cosine = np.sin(angle), np.cos(angle)
        # Preserve the calculation order to reproduce long CartPole-v1 trajectories.
        radial_force_x = mass_length * np.square(angular_velocity) * sine
        drive_acceleration = (force + radial_force_x) / total_mass

        # The factor 4/3 comes from the inertia of a uniform rod about its pivot.
        effective_length = cls._half_pole_length * (
            4 / 3 - cls._pole_mass * np.square(cosine) / total_mass
        )
        angular_acceleration = (
            cls._gravity * sine - drive_acceleration * cosine
        ) / effective_length
        if pole_accel_noise:
            angular_acceleration += pole_accel_noise
        reaction_acceleration = mass_length * angular_acceleration * cosine / total_mass
        cart_acceleration = drive_acceleration - reaction_acceleration

        # Forward Euler advances positions with the velocities before this step.
        return (
            position + cls.time_step * velocity,
            velocity + cls.time_step * cart_acceleration,
            angle + cls.time_step * angular_velocity,
            angular_velocity + cls.time_step * angular_acceleration,
        )

    @classmethod
    def terminated(cls, states):
        """Check the track and pole limits for one state or a batch of states."""
        states = np.asarray(states)
        return (np.abs(states[..., 0]) > cls.position_limit) | (
            np.abs(states[..., 2]) > cls.angle_limit
        )

    def _step_force(self, force, *, pole_accel_noise_std=0.0):
        if self._state is None:
            raise RuntimeError("call reset before stepping the environment")
        pole_accel_noise = (
            self._rng.normal(0.0, pole_accel_noise_std) if pole_accel_noise_std else 0.0
        )
        self._state[:] = self._integrate_force(
            self._state, force, pole_accel_noise=pole_accel_noise
        )
        self._steps += 1
        terminated = bool(self.terminated(self._state))
        truncated = self._steps >= self.max_episode_steps
        return self._state.astype(np.float32), 1.0, terminated, truncated, {}


class CartPole(_CartPoleDynamics):
    """Balance a pole with the standard CartPole-v1 dynamics.

    Observations contain cart position, cart velocity, pole angle in radians,
    and pole angular velocity. Actions 0 and 1 push left and right. Each step
    earns 1, including a physical failure. The time limit is a truncation.
    Call reset after either episode-ending flag.
    """

    env_id = "CartPole-v1"
    num_actions = 2

    def step(self, action):
        if not isinstance(action, Integral) or action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        force = self._force_magnitude if action == 1 else -self._force_magnitude
        return self._step_force(force)


class ContinuousCartPole(_CartPoleDynamics):
    """Balance the same pole with a continuous action u applying 10u newtons.

    A positive pole_accel_noise_std adds independent zero-mean Gaussian noise
    to the pole angular acceleration each step, in radians per second squared.
    The perturbed acceleration also enters the cart's reaction force.
    """

    env_id = "Continuous CartPole"
    action_low = (-1.0,)
    action_high = (1.0,)

    def __init__(
        self,
        max_episode_steps=_CartPoleDynamics.default_max_episode_steps,
        *,
        pole_accel_noise_std=0.0,
    ):
        super().__init__(max_episode_steps)
        if (
            not isinstance(pole_accel_noise_std, Real)
            or not isfinite(pole_accel_noise_std)
            or pole_accel_noise_std < 0
        ):
            raise ValueError("pole_accel_noise_std must be finite and nonnegative")
        self.pole_accel_noise_std = float(pole_accel_noise_std)

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (1,) or not -1 <= action[0] <= 1:
            raise ValueError("expected one normalized force in [-1, 1]")
        return self._step_force(
            float(action[0]) * self._force_magnitude,
            pole_accel_noise_std=self.pole_accel_noise_std,
        )
