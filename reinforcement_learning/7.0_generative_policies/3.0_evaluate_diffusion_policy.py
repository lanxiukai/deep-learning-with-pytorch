"""Load saved diffusion/Gaussian policies and evaluate real rolling execution.

Optional direction evaluation: ai-notebooks@16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc,
7.4d-generative-policies-and-flow-q-learning.md sections1–3.

Run 1.0_diffusion_policy.py first. CHECKPOINT_RUN=None selects its latest complete
run directory. Frozen normalization and window settings come from each artifact.
"""

from pathlib import Path

import numpy as np
import torch

from dl_utils.classical_rl.reporting import create_run, save_report, write_json
from dl_utils.generative_policies.checkpointing import load_policy
from dl_utils.generative_policies.evaluation import evaluate_diffusion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = PROJECT_ROOT / "output/reinforcement_learning/diffusion_policy_training"
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/diffusion_policy_evaluation"
CHECKPOINT_RUN = None
EPISODES = 12
SEED = 27000


def main():
    torch.set_num_threads(1)
    training = (
        Path(CHECKPOINT_RUN)
        if CHECKPOINT_RUN is not None
        else max(
            path
            for path in TRAINING_ROOT.iterdir()
            if (path / "run_metrics.json").is_file()
        )
    )
    sources = (
        [Path(__file__).relative_to(PROJECT_ROOT)]
        + [
            Path(f"dl_utils/generative_policies/{name}.py")
            for name in ("networks", "sampling", "checkpointing", "evaluation", "data")
        ]
        + [Path("dl_utils/offline_rl/datasets.py")]
    )
    output = create_run(
        OUTPUT_DIR,
        {
            "checkpoint_run": training.relative_to(PROJECT_ROOT).as_posix(),
            "episodes": EPISODES,
            "torch_version": str(torch.__version__),
            "device": "cpu",
            "evaluation_seed": SEED,
            "selection": "all fixed-budget checkpoints; no retraining/selection",
        },
        sources=sources,
        project_root=PROJECT_ROOT,
    )
    returns, successes, metrics = {}, {}, []
    for checkpoint in sorted(training.glob("*/training.pth")):
        models, extra = load_policy(checkpoint)
        recipe = extra["recipe"]
        for execution_horizon in sorted(
            {
                1,
                recipe["execution_horizon"],
                recipe["prediction_horizon"] - recipe["observation_horizon"] + 1,
            }
        ):
            evaluation = evaluate_diffusion(
                models["policy"],
                recipe,
                extra["dataset_metadata"],
                seed=SEED + recipe["seed"] * 100,
                episodes=EPISODES,
                execution_horizon=execution_horizon,
            )
            label = f"{recipe['method']}: execute {execution_horizon}"
            returns.setdefault(label, []).append([evaluation["mean_return"]])
            successes.setdefault(label, []).append([evaluation["success_rate"]])
            metrics.append(
                {
                    "checkpoint": checkpoint.relative_to(PROJECT_ROOT).as_posix(),
                    "training_seed": recipe["seed"],
                    "method": recipe["method"],
                    **evaluation,
                }
            )
    write_json(output / "evaluations.json", metrics)
    metadata = {
        "unit": "training seed; within-policy evaluation episodes averaged first",
        "inference": "full action prediction; execute only declared future slice; reset history between real episodes",
        "training_data_feedback": False,
    }
    save_report(
        output,
        {key: np.asarray(value) for key, value in returns.items()},
        steps=np.array([1]),
        xlabel="Frozen checkpoint evaluation",
        ylabel="Mean real closed-loop return",
        title="Diffusion Policy execution-window comparison",
        metadata=metadata,
        name="returns",
    )
    save_report(
        output,
        {key: np.asarray(value) for key, value in successes.items()},
        steps=np.array([1]),
        xlabel="Frozen checkpoint evaluation",
        ylabel="Success rate",
        title="Independent obstacle-detour success",
        metadata=metadata,
        name="success",
    )
    print(f"Saved independent DP evaluation: {output.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
