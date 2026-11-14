"""Immutable transition logs, whole-trajectory splits, and training-only scaling."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = {"train": 0, "validation": 1, "test": 2}
FIELDS = (
    "observations",
    "actions",
    "rewards",
    "next_observations",
    "terminated",
    "truncated",
    "episode_ids",
    "split",
)


@dataclass(frozen=True)
class FrozenDataset:
    arrays: dict
    metadata: dict

    def indices(self, split: str = "train"):
        return np.flatnonzero(self.arrays["split"] == SPLITS[split])

    def sample(
        self, batch_size: int, rng: np.random.Generator, split: str = "train"
    ) -> dict:
        indices = rng.choice(self.indices(split), size=batch_size, replace=True)
        return {name: array[indices] for name, array in self.arrays.items()}

    def normalize_observations(self, observations):
        norm = self.metadata["normalization"]
        return (
            np.asarray(observations) - np.asarray(norm["observation_mean"])
        ) / np.asarray(norm["observation_std"])

    def normalize_actions(self, actions):
        low, high = (
            np.asarray(self.metadata["action_low"]),
            np.asarray(self.metadata["action_high"]),
        )
        return 2 * (np.asarray(actions) - low) / (high - low) - 1

    def denormalize_actions(self, actions):
        low, high = (
            np.asarray(self.metadata["action_low"]),
            np.asarray(self.metadata["action_high"]),
        )
        return low + (np.asarray(actions) + 1) * (high - low) / 2


def split_trajectories(episode_ids, *, seed: int):
    """70/15/15 split by complete episode, with all three sets nonempty."""
    episodes = np.unique(episode_ids)
    if len(episodes) < 7:
        raise ValueError("At least seven complete trajectories are required.")
    episodes = np.random.default_rng(seed).permutation(episodes)
    train_end = min(len(episodes) - 2, int(0.7 * len(episodes)))
    validation_end = min(
        len(episodes) - 1, max(train_end + 1, int(0.85 * len(episodes)))
    )
    assignment = {
        int(episode): split
        for split, group in enumerate(np.split(episodes, [train_end, validation_end]))
        for episode in group
    }
    return np.array(
        [assignment[int(episode)] for episode in episode_ids], dtype=np.int8
    )


def finalize_dataset(arrays: dict, metadata: dict, *, split_seed: int):
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    arrays["split"] = split_trajectories(arrays["episode_ids"], seed=split_seed)
    train_observations = arrays["observations"][arrays["split"] == 0]
    metadata = dict(metadata)
    metadata["normalization"] = {
        "observation_mean": train_observations.mean(axis=0).tolist(),
        "observation_std": np.maximum(train_observations.std(axis=0), 1e-3).tolist(),
        "fitted_split": "train trajectories only",
        "action_transform": "affine legal environment bounds to [-1,1]; no data fitting",
    }
    metadata["split_seed"] = split_seed
    metadata["split_counts"] = {
        name: {
            "transitions": int((arrays["split"] == index).sum()),
            "trajectories": len(
                np.unique(arrays["episode_ids"][arrays["split"] == index])
            ),
        }
        for name, index in SPLITS.items()
    }
    return arrays, metadata


def collect_mixed_dataset(
    env_factory,
    *,
    episodes: int,
    seed: int,
    noise_std: float,
    expert_fraction: float,
    noisy_fraction: float,
):
    """Collect fixed multi-step expert/noisy-expert/random behavior logs.

    Each episode keeps its behavior class. Reset observations are never used as
    predecessor-episode successors. Noise is in physical action units.
    """
    if min(expert_fraction, noisy_fraction, 1 - expert_fraction - noisy_fraction) < 0:
        raise ValueError("Behavior fractions must define a probability distribution.")
    rng = np.random.default_rng(seed)
    arrays = {name: [] for name in FIELDS if name != "split"}
    qualities = []
    env = env_factory()
    for episode in range(episodes):
        behavior = int(
            rng.choice(
                3,
                p=[
                    expert_fraction,
                    noisy_fraction,
                    1 - expert_fraction - noisy_fraction,
                ],
            )
        )
        observation = env.reset(seed=seed + 1000 + episode)
        total, length = 0.0, 0
        while True:
            if behavior == 2:
                action = rng.uniform(env.action_low, env.action_high)
            else:
                action = env.expert(observation)
                if behavior == 1:
                    action = action + rng.normal(0, noise_std, env.action_dim)
            action = np.clip(action, env.action_low, env.action_high).astype(np.float32)
            successor, reward, terminated, truncated, _ = env.step(action)
            for name, value in zip(
                FIELDS[:-1],
                (
                    observation,
                    action,
                    reward,
                    successor,
                    terminated,
                    truncated,
                    episode,
                ),
                strict=True,
            ):
                arrays[name].append(value)
            total += reward
            length += 1
            observation = successor
            if terminated or truncated:
                break
        qualities.append(
            {
                "episode": episode,
                "behavior": ("expert", "noisy_expert", "random")[behavior],
                "return": total,
                "length": length,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "reset_seed": seed + 1000 + episode,
            }
        )
    arrays = {
        name: np.asarray(
            values,
            dtype=np.float32
            if name in FIELDS[:4]
            else bool
            if name in ("terminated", "truncated")
            else np.int64,
        )
        for name, values in arrays.items()
    }
    metadata = {
        "format_version": 1,
        "task": "ContinuousControl",
        "source": "analytic bounded PD expert, noisy expert, uniform random behavior",
        "collection": {
            "episodes": episodes,
            "seed": seed,
            "noise_std": noise_std,
            "expert_fraction": expert_fraction,
            "noisy_fraction": noisy_fraction,
        },
        "environment": {"horizon": env.horizon, "dt": env.dt},
        "action_low": env.action_low.tolist(),
        "action_high": env.action_high.tolist(),
        "units": "raw observations, executed physical actions and unmodified rewards",
        "end_semantics": "bootstrap through external truncation; mask only true termination; preserve terminal successor",
        "trajectories": qualities,
        "collection_environment_steps": len(arrays["rewards"]),
    }
    return finalize_dataset(arrays, metadata, split_seed=seed + 1)


def save_dataset(directory: Path, arrays: dict, metadata: dict) -> None:
    """Create a frozen dataset directory; never replace an existing dataset."""
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "dataset.npz", allow_pickle=False, **arrays)
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_dataset(directory: Path) -> FrozenDataset:
    with np.load(directory / "dataset.npz", allow_pickle=False) as source:
        arrays = {name: np.array(source[name], copy=True) for name in source.files}
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if any(name not in arrays for name in FIELDS):
        raise ValueError("Dataset is missing required transition fields.")
    size = len(arrays["rewards"])
    if any(len(array) != size for array in arrays.values()):
        raise ValueError("Every transition array must have the same leading dimension.")
    for episode in np.unique(arrays["episode_ids"]):
        if len(np.unique(arrays["split"][arrays["episode_ids"] == episode])) != 1:
            raise ValueError("A trajectory crosses dataset splits.")
    for array in arrays.values():
        array.setflags(write=False)
    return FrozenDataset(arrays, metadata)
