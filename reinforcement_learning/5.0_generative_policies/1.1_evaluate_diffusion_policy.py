"""Load saved diffusion/Gaussian policies and evaluate real rolling execution.

Current A2 evaluation reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A2-spatial-and-embodied-intelligence/A2.0a-diffusion-policy.md sections 1-3.

Run 1.0_diffusion_policy.py first. CHECKPOINT_RUN=None selects its completed training output. Frozen normalization and window settings come from each artifact.
"""

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.policy_learning.checkpointing import completed_policy_run, load_policy
from dl_utils.policy_learning.evaluation import evaluate_diffusion
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = PROJECT_ROOT / "output/rl/generative_policies/diffusion_policy_training"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/generative_policies/diffusion_policy_evaluation"
CHECKPOINT_RUN = None
EPISODES = 12
SEED = 27000


def main():
    torch.set_num_threads(1)
    training = (
        Path(CHECKPOINT_RUN)
        if CHECKPOINT_RUN is not None
        else completed_policy_run(TRAINING_ROOT)
    ).resolve(strict=True)
    checkpoints = sorted(training.glob("*/training.pth"))
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/policy_learning/generative_networks.py"),
        Path("dl_utils/policy_learning/sampling.py"),
        Path("dl_utils/policy_learning/checkpointing.py"),
        Path("dl_utils/policy_learning/evaluation.py"),
        Path("dl_utils/policy_learning/demonstrations.py"),
        Path("dl_utils/policy_learning/datasets.py"),
    ]
    output = create_run(
        OUTPUT_DIR,
        {
            "checkpoint_run": training.relative_to(
                PROJECT_ROOT, walk_up=True
            ).as_posix(),
            "episodes": EPISODES,
            "torch_version": str(torch.__version__),
            "device": "cpu",
            "evaluation_seed": SEED,
            "selection": "all fixed-budget checkpoints; no retraining/selection",
        },
        sources=sources,
        project_root=PROJECT_ROOT,
        inputs=checkpoints,
    )
    returns, successes, metrics = {}, {}, []
    for checkpoint in tqdm(
        checkpoints, desc="Evaluate diffusion policies", unit="checkpoint"
    ):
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
                    "checkpoint": checkpoint.relative_to(
                        PROJECT_ROOT, walk_up=True
                    ).as_posix(),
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
    print(
        f"Saved independent DP evaluation: {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )


if __name__ == "__main__":
    main()
