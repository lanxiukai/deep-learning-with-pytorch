"""Collect balanced upper/lower detour demonstrations, split by whole episode.

Optional direction data preparation: ai-notebooks@16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc,
7.4d-generative-policies-and-flow-q-learning.md sections1–3.

The hidden expert mode never enters the policy observation. The fixed dataset
contains real trajectories, end flags and executed actions, not synthetic pairs.
"""

from pathlib import Path
from time import perf_counter

from dl_utils.classical_rl.reporting import create_run, write_json
from dl_utils.generative_policies.data import collect_demonstrations
from dl_utils.offline_rl.datasets import load_dataset, save_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/detour_demonstrations_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/detour_data"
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
            Path(__file__).relative_to(PROJECT_ROOT),
            Path("dl_utils/generative_policies/data.py"),
            Path("dl_utils/offline_rl/datasets.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    started = perf_counter()
    arrays, metadata = collect_demonstrations(episodes=EPISODES, seed=SEED)
    metadata["collection_seconds"] = perf_counter() - started
    metadata["collection_record"] = output.relative_to(PROJECT_ROOT).as_posix()
    save_dataset(DATA_DIR, arrays, metadata)
    write_json(output / "dataset_summary.json", metadata)
    print(f"Saved frozen demonstrations: {DATA_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
