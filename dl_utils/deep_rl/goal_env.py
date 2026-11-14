"""Deterministic sparse goal reaching with a true finite time horizon."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GoalTask:
    horizon: int = 30
    tolerance: float = 0.08
    dt: float = 0.1
    acceleration: float = 0.25
    damping: float = 0.75
    goal_low: float = -0.8
    goal_high: float = 0.8
    initial_position_range: float = 0.2
    failure_bound: float | None = None
    cutoff: int | None = None

    def __post_init__(self):
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 2
        ):
            raise ValueError("horizon must be an integer of at least two.")
        if (
            not 0 < self.tolerance
            or not 0 < self.dt
            or not 0 <= self.damping < 1
            or not 0 < self.acceleration
        ):
            raise ValueError(
                "Tolerance, dt and acceleration must be positive; damping in [0,1)."
            )
        if not self.goal_low < self.goal_high or self.initial_position_range < 0:
            raise ValueError("Original goal and initial-state ranges must be valid.")
        if self.failure_bound is not None and self.failure_bound <= 0:
            raise ValueError("failure_bound must be positive or None.")
        if self.cutoff is not None and (
            not isinstance(self.cutoff, int) or self.cutoff < 1
        ):
            raise ValueError("cutoff must be positive or None.")


def transition_labels(
    next_states, goals, physical_failure, external_cutoff, task: GoalTask
):
    """Recompute goal rewards/success and physical/time ending identities.

    Success deliberately does not terminate. Remaining time belongs to the
    physical state, so a true horizon remains terminal after goal relabeling.
    """
    next_states, goals = np.asarray(next_states), np.asarray(goals)
    success = np.abs(next_states[..., 0] - goals[..., 0]) <= task.tolerance
    rewards = np.where(success, 0.0, -1.0).astype(np.float32)
    failure = np.asarray(physical_failure, dtype=bool)
    if task.failure_bound is not None:
        failure = failure | (np.abs(next_states[..., 0]) > task.failure_bound)
    terminated = failure | (next_states[..., 2] <= 0)
    truncated = np.asarray(external_cutoff, dtype=bool) & ~terminated
    return rewards, success, terminated, truncated


class GoalReach:
    """State [position, velocity, time remaining], plus an independent goal.

    Initial position is uniform in ±initial_position_range, velocity is zero,
    and desired goal is uniform in [goal_low,goal_high]. The goal affects only
    reward/evaluation, never dynamics. A successful intermediate state continues
    to the true horizon. No auto-reset is performed.
    """

    observation_dim = 4
    action_dim = 1
    action_low = np.array([-1.0], dtype=np.float32)
    action_high = np.array([1.0], dtype=np.float32)

    def __init__(self, task: GoalTask | None = None):
        self.task = GoalTask() if task is None else task
        self.rng = np.random.default_rng()
        self.state = np.zeros(3, dtype=np.float32)
        self.desired_goal = np.zeros(1, dtype=np.float32)
        self.elapsed = 0
        self.done = True

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = np.array(
            [
                self.rng.uniform(
                    -self.task.initial_position_range, self.task.initial_position_range
                ),
                0,
                1,
            ],
            dtype=np.float32,
        )
        self.desired_goal = np.array(
            [self.rng.uniform(self.task.goal_low, self.task.goal_high)],
            dtype=np.float32,
        )
        self.elapsed, self.done = 0, False
        return self.observation()

    def observation(self):
        return np.concatenate((self.state, self.desired_goal)).astype(np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished goal episode.")
        action = np.asarray(action, dtype=np.float32)
        if (
            action.shape != (1,)
            or not np.isfinite(action).all()
            or (action < self.action_low).any()
            or (action > self.action_high).any()
        ):
            raise ValueError("Action must be a finite one-vector within [-1,1].")
        position, velocity = self.state[:2]
        velocity = self.task.damping * velocity + self.task.acceleration * action[0]
        position = position + self.task.dt * velocity
        self.elapsed += 1
        self.state = np.array(
            [position, velocity, max(0, 1 - self.elapsed / self.task.horizon)],
            dtype=np.float32,
        )
        failed = (
            self.task.failure_bound is not None
            and abs(position) > self.task.failure_bound
        )
        cutoff = self.task.cutoff is not None and self.elapsed >= self.task.cutoff
        reward, success, terminated, truncated = transition_labels(
            self.state, self.desired_goal, failed, cutoff, self.task
        )
        self.done = bool(terminated or truncated)
        return (
            self.observation(),
            float(reward),
            bool(terminated),
            bool(truncated),
            {
                "success": bool(success),
                "physical_failure": bool(failed),
                "achieved_goal": self.state[:1].copy(),
                "desired_goal": self.desired_goal.copy(),
            },
        )
