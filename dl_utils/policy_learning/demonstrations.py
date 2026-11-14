"""A multimodal obstacle-detour task and aligned demonstration windows."""

import numpy as np

from dl_utils.policy_learning.datasets import finalize_dataset


class DetourReaching:
    """Point control from (-1,0) to (1,0), around a radius-.32 obstacle.

    Observation [x,y,goal_x,goal_y]; actions bounded [-1,1]^2 move .1 per step.
    Segment collision or goal distance <.12 truly terminates. Horizon40 is an
    external cutoff. Reward is distance progress minus .01, success+2/failure-2.
    """

    observation_dim = 4
    action_dim = 2
    action_low = np.array([-1, -1], dtype=np.float32)
    action_high = np.array([1, 1], dtype=np.float32)

    def __init__(self, horizon=40):
        self.horizon = horizon
        self.position = np.zeros(2, dtype=np.float32)
        self.goal = np.array([1.0, 0.0], dtype=np.float32)
        self.steps, self.finished = 0, True

    def observation(self):
        return np.concatenate((self.position, self.goal)).astype(np.float32)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.position = np.array([-1.0, 0.0], dtype=np.float32) + rng.uniform(
            -0.025, 0.025, 2
        ).astype(np.float32)
        self.steps, self.finished = 0, False
        return self.observation()

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset before stepping a finished trajectory.")
        action = np.asarray(action, dtype=np.float32)
        if (
            action.shape != (2,)
            or not np.isfinite(action).all()
            or np.any(np.abs(action) > 1 + 1e-6)
        ):
            raise ValueError("Action must be a finite bounded two-vector.")
        old = self.position.copy()
        self.position = old + 0.1 * action
        delta = self.position - old
        fraction = np.clip(
            -np.dot(old, delta) / max(float(np.dot(delta, delta)), 1e-12), 0, 1
        )
        collision = bool(np.linalg.norm(old + fraction * delta) < 0.32)
        success = bool(np.linalg.norm(self.position - self.goal) < 0.12)
        failure = collision or bool(np.any(np.abs(self.position) > 1.8))
        self.steps += 1
        terminated = success or failure
        truncated = self.steps >= self.horizon and not terminated
        self.finished = terminated or truncated
        reward = float(
            np.linalg.norm(old - self.goal)
            - np.linalg.norm(self.position - self.goal)
            - 0.01
            + 2 * success
            - 2 * failure
        )
        return (
            self.observation(),
            reward,
            terminated,
            truncated,
            {"success": success, "collision": collision, "steps": self.steps},
        )


def collect_demonstrations(*, episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    names = (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "terminated",
        "truncated",
        "episode_ids",
        "modes",
    )
    arrays = {name: [] for name in names}
    qualities = []
    env = DetourReaching()
    for episode in range(episodes):
        mode = 1 if episode % 2 else -1
        waypoints = np.array([[-0.45, mode * 0.55], [0.45, mode * 0.55], [1, 0]])
        phase = 0
        observation = env.reset(seed=seed + episode + 1000)
        total = 0.0
        while True:
            if phase < 2 and np.linalg.norm(observation[:2] - waypoints[phase]) < 0.1:
                phase += 1
            action = np.clip(
                6 * (waypoints[phase] - observation[:2]) + rng.normal(0, 0.025, 2),
                -1,
                1,
            ).astype(np.float32)
            successor, reward, done, truncated, info = env.step(action)
            for name, value in zip(
                names,
                (
                    observation,
                    action,
                    reward,
                    successor,
                    done,
                    truncated,
                    episode,
                    mode,
                ),
                strict=True,
            ):
                arrays[name].append(value)
            observation = successor
            total += reward
            if done or truncated:
                break
        qualities.append(
            {
                "episode": episode,
                "mode": mode,
                "return": total,
                "success": info["success"],
                "steps": info["steps"],
                "reset_seed": seed + episode + 1000,
            }
        )
    arrays = {
        name: np.asarray(
            value,
            dtype=bool
            if name in ("terminated", "truncated")
            else np.int64
            if name in ("episode_ids", "modes")
            else np.float32,
        )
        for name, value in arrays.items()
    }
    metadata = {
        "format_version": 1,
        "task": "DetourReaching",
        "source": "closed-loop waypoint expert; balanced upper/lower modes hidden from policy observations",
        "seed": seed,
        "action_low": env.action_low.tolist(),
        "action_high": env.action_high.tolist(),
        "trajectories": qualities,
        "collection_environment_steps": len(arrays["rewards"]),
        "window_padding": "repeat first observation and first/last action within each same trajectory",
        "alignment": "observation before action; prediction starts at t-observation_horizon+1",
    }
    return finalize_dataset(arrays, metadata, split_seed=seed + 1)


def demonstration_windows(
    dataset, *, observation_horizon: int, prediction_horizon: int, split: str
):
    """One window per real transition; pad within trajectory, never across resets."""
    observations, actions = [], []
    raw = dataset.arrays
    valid = set(dataset.indices(split).tolist())
    for episode in np.unique(raw["episode_ids"]):
        positions = np.flatnonzero(raw["episode_ids"] == episode)
        for offset, position in enumerate(positions):
            if int(position) not in valid:
                continue
            start = offset - observation_horizon + 1
            observation_indices = positions[
                np.clip(np.arange(start, offset + 1), 0, len(positions) - 1)
            ]
            action_indices = positions[
                np.clip(
                    np.arange(start, start + prediction_horizon), 0, len(positions) - 1
                )
            ]
            observations.append(raw["observations"][observation_indices])
            actions.append(raw["actions"][action_indices])
    return dataset.normalize_observations(np.asarray(observations)).astype(
        np.float32
    ), dataset.normalize_actions(np.asarray(actions)).astype(np.float32)
