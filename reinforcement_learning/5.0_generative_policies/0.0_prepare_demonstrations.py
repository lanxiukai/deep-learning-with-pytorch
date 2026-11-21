"""Collect balanced upper/lower detour demonstrations, split by whole episode.

Current A2 data preparation reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A2-spatial-and-embodied-intelligence/A2.0a-diffusion-policy.md sections 1-3.

The hidden expert mode never enters the policy observation. The fixed dataset
contains real trajectories, end flags and executed actions, not synthetic pairs.
"""

from pathlib import Path
from time import perf_counter

from tqdm import tqdm

from dl_utils.policy_learning.dataset_io import load_dataset, save_dataset
from dl_utils.policy_learning.demonstrations import collect_demonstrations
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/detour_demonstrations_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/generative_policies/detour_data"
EPISODES = 160
SEED = 704


def main():
    if DATA_DIR.exists():
        dataset = load_dataset(DATA_DIR)
        print(
            f"Retained frozen demonstrations ({len(dataset.arrays['rewards'])} transitions)"
        )
        return
    output = create_run(
        OUTPUT_DIR,
        {"episodes": EPISODES, "seed": SEED},
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/policy_learning/demonstrations.py"),
            Path("dl_utils/policy_learning/datasets.py"),
            Path("dl_utils/policy_learning/dataset_io.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    started = perf_counter()
    with tqdm(
        total=EPISODES, desc="Collect detour demonstrations", unit="episode"
    ) as progress:
        arrays, metadata = collect_demonstrations(
            episodes=EPISODES, seed=SEED, on_episode_complete=progress.update
        )
    metadata["collection_seconds"] = perf_counter() - started
    metadata["collection_record"] = output.relative_to(PROJECT_ROOT).as_posix()
    save_dataset(DATA_DIR, arrays, metadata)
    write_json(output / "dataset_summary.json", metadata)
    print(f"Saved frozen demonstrations: {DATA_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
