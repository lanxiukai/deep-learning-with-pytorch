"""Prepare the immutable mixed-quality log for the optional BC/IQL comparison.

Run from the repository root. Creates one versioned fixed dataset plus a fixed
collection record. Existing fixed data are read and never replaced.
Current reading: 7.4b, ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
Retained CQL/FQL extensions can reuse this same log without recollection.
"""

from pathlib import Path
from time import perf_counter

from tqdm import tqdm

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.policy_learning.dataset_io import load_dataset, save_dataset
from dl_utils.policy_learning.datasets import collect_mixed_dataset
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/mixed_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/offline_rl/offline_data"
EPISODES = 120
SEED = 702
NOISE_STD = 0.5
EXPERT_FRACTION = 0.35
NOISY_FRACTION = 0.4
HORIZON = 60
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    if DATA_DIR.exists():
        dataset = load_dataset(DATA_DIR)
        print(
            f"Retained frozen dataset: {DATA_DIR.relative_to(PROJECT_ROOT)} ({len(dataset.arrays['rewards'])} transitions)"
        )
        return
    config = {
        "theory_ref": THEORY_REF,
        "episodes": EPISODES,
        "seed": SEED,
        "noise_std": NOISE_STD,
        "expert_fraction": EXPERT_FRACTION,
        "noisy_fraction": NOISY_FRACTION,
        "horizon": HORIZON,
        "dataset": DATA_DIR.relative_to(PROJECT_ROOT).as_posix(),
    }
    output = create_run(
        OUTPUT_DIR,
        config,
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/policy_learning/datasets.py"),
            Path("dl_utils/policy_learning/dataset_io.py"),
            Path("dl_utils/deep_rl/environments.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    started = perf_counter()
    with tqdm(total=EPISODES, desc="Collect mixed dataset", unit="episode") as progress:
        arrays, metadata = collect_mixed_dataset(
            lambda: ContinuousControl(horizon=HORIZON),
            episodes=EPISODES,
            seed=SEED,
            noise_std=NOISE_STD,
            expert_fraction=EXPERT_FRACTION,
            noisy_fraction=NOISY_FRACTION,
            on_episode_complete=progress.update,
        )
    metadata["collection_seconds"] = perf_counter() - started
    metadata["collection_record"] = output.relative_to(PROJECT_ROOT).as_posix()
    save_dataset(DATA_DIR, arrays, metadata)
    write_json(output / "dataset_summary.json", metadata)
    print(f"Saved frozen offline dataset: {DATA_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
