"""Original-goal and same-episode future HER replay, with immutable raw data."""

import copy
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from dl_utils.goal_conditioned_rl.environments import GoalTask, transition_labels


class GoalEpisodeReplay:
    def __init__(self, task: GoalTask, capacity_episodes=256):
        if capacity_episodes < 1:
            raise ValueError("capacity_episodes must be positive.")
        self.task, self.capacity_episodes = task, capacity_episodes
        self.episodes = []

    def __len__(self):
        return sum(len(episode["actions"]) for episode in self.episodes)

    def add_episode(
        self, states, actions, desired_goal, rewards, physical_failure, truncated
    ):
        data = {
            "states": np.array(states, dtype=np.float32, copy=True),
            "actions": np.array(actions, dtype=np.float32, copy=True),
            "goal": np.array(desired_goal, dtype=np.float32, copy=True),
            "rewards": np.array(rewards, dtype=np.float32, copy=True),
            "physical_failure": np.array(physical_failure, dtype=bool, copy=True),
            "truncated": np.array(truncated, dtype=bool, copy=True),
        }
        length = len(data["actions"])
        if (
            length < 1
            or data["states"].shape != (length + 1, 3)
            or data["actions"].shape != (length, 1)
            or data["goal"].shape != (1,)
        ):
            raise ValueError(
                "Replay needs raw states[T+1,3], actions[T,1] and one original goal."
            )
        if any(
            data[key].shape != (length,)
            for key in ("rewards", "physical_failure", "truncated")
        ):
            raise ValueError(
                "Scalar transition records must match the real episode length."
            )
        if any(not np.isfinite(value).all() for value in data.values()):
            raise ValueError("Raw goal episodes must be finite.")
        if not np.isclose(data["states"][0, 2], 1) or not np.allclose(
            np.diff(data["states"][:, 2]), -1 / self.task.horizon, atol=1e-6
        ):
            raise ValueError(
                "Replay must begin at reset and preserve the real time sequence."
            )
        expected, success, terminated, cutoffs = transition_labels(
            data["states"][1:],
            data["goal"],
            data["physical_failure"],
            data["truncated"],
            self.task,
        )
        if (
            not np.array_equal(expected, data["rewards"])
            or (terminated | cutoffs)[:-1].any()
            or not (terminated | cutoffs)[-1]
        ):
            raise ValueError(
                "Raw rewards and the episode's physical/time boundary must match the task."
            )
        data["success"], data["terminated"], data["truncated"] = (
            success,
            terminated,
            cutoffs,
        )
        for values in data.values():
            values.setflags(write=False)
        self.episodes.append(data)
        if len(self.episodes) > self.capacity_episodes:
            self.episodes.pop(0)

    def sample(self, batch_size: int, rng, relabel_rng, *, replay_k=4):
        if not self.episodes or batch_size < 1 or replay_k < 0:
            raise ValueError(
                "Sample a positive batch from nonempty replay with replay_k>=0."
            )
        episode_indices = rng.integers(len(self.episodes), size=batch_size)
        times = np.array(
            [
                rng.integers(len(self.episodes[index]["actions"]))
                for index in episode_indices
            ]
        )
        relabeled = relabel_rng.random(batch_size) < replay_k / (1 + replay_k)
        future_indices = np.full(batch_size, -1, dtype=int)
        fields = {
            key: []
            for key in (
                "obs",
                "actions",
                "next_obs",
                "rewards",
                "terminated",
                "truncated",
                "success",
                "goals",
                "original_goals",
            )
        }
        for sample, (index, time) in enumerate(
            zip(episode_indices, times, strict=True)
        ):
            episode = self.episodes[index]
            goal = episode["goal"].copy()
            if relabeled[sample]:
                # Includes the immediate successor and the last achieved state.
                future = int(relabel_rng.integers(time + 1, len(episode["states"])))
                future_indices[sample] = future
                goal = episode["states"][future, :1].copy()
            state, next_state = episode["states"][time], episode["states"][time + 1]
            reward, success, terminated, truncated = transition_labels(
                next_state,
                goal,
                episode["physical_failure"][time],
                episode["truncated"][time],
                self.task,
            )
            for key, value in (
                ("obs", np.concatenate((state, goal))),
                ("actions", episode["actions"][time].copy()),
                ("next_obs", np.concatenate((next_state, goal))),
                ("rewards", [float(reward)]),
                ("terminated", [bool(terminated)]),
                ("truncated", [bool(truncated)]),
                ("success", [bool(success)]),
                ("goals", goal),
                ("original_goals", episode["goal"].copy()),
            ):
                fields[key].append(value)
        batch: dict[str, Any] = {
            key: torch.as_tensor(np.asarray(value), dtype=torch.float32)
            for key, value in fields.items()
        }
        batch.update(
            episode_indices=episode_indices,
            times=times,
            future_indices=future_indices,
            relabeled=relabeled,
        )
        return batch

    def state_dict(self):
        return copy.deepcopy(
            {
                "task": asdict(self.task),
                "capacity_episodes": self.capacity_episodes,
                "episodes": self.episodes,
            }
        )

    def load_state_dict(self, state):
        if (
            state["task"] != asdict(self.task)
            or state["capacity_episodes"] != self.capacity_episodes
        ):
            raise ValueError("Checkpoint goal task and replay capacity must match.")
        self.episodes = copy.deepcopy(state["episodes"])
        for episode in self.episodes:
            for values in episode.values():
                values.setflags(write=False)
