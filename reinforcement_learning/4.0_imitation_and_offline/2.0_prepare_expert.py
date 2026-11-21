"""Collect one immutable analytic-expert trajectory set for BC and PPO-GAIL.

Whole trajectories define train/validation/test splits. Record raw physical
actions, actual returns, ending semantics and training-only normalization.
CPU environment only; existing data is reused without modification.
BC can be studied independently through current 7.4b, ai-notebooks
a9023afa71ebca097dffabf786d770534a16848c. This expert-only log supports the
retained BC/GAIL comparison; the same-log BC/IQL route uses 1.0_prepare_dataset.py.
"""

from pathlib import Path

from tqdm import tqdm

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.policy_learning.dataset_io import load_dataset, save_dataset
from dl_utils.policy_learning.datasets import collect_mixed_dataset

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/expert_control_v1"
EPISODES = 80
SEED = 314
HORIZON = 60


def main():
    if DATA_DIR.exists():
        dataset = load_dataset(DATA_DIR)
        print(
            {
                "reused_immutable_dataset": str(DATA_DIR),
                "transitions": len(dataset.arrays["rewards"]),
            }
        )
        return DATA_DIR
    with tqdm(
        total=EPISODES, desc="Collect expert trajectories", unit="episode"
    ) as progress:
        arrays, metadata = collect_mixed_dataset(
            lambda: ContinuousControl(HORIZON),
            episodes=EPISODES,
            seed=SEED,
            noise_std=0.0,
            expert_fraction=1.0,
            noisy_fraction=0.0,
            on_episode_complete=progress.update,
        )
    metadata["purpose"] = (
        "The identical expert trajectories for BC and PPO-GAIL; no further expert queries during learning."
    )
    metadata["source_entry"] = Path(__file__).relative_to(PROJECT_ROOT).as_posix()
    save_dataset(DATA_DIR, arrays, metadata)
    print(
        {
            "created": str(DATA_DIR),
            "transitions": len(arrays["rewards"]),
            "split_counts": metadata["split_counts"],
        }
    )
    return DATA_DIR


if __name__ == "__main__":
    main()
