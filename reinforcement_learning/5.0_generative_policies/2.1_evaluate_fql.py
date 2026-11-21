"""Evaluate loaded Gaussian/flow BC/FQL policies without changing fixed logs.

Current map reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
7.1-rl-technical-map.md section 6.2. FQL is a retained extension, not a current
implementation candidate. Pinned historical derivation:
ai-notebooks@16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc,
7.4d-generative-policies-and-flow-q-learning.md sections 4-6 (removed from the
current curriculum).

Run 2.0_fql.py first. FQL deployment calls only the one-step student; full flow
BC calls every teacher integration step. Zero-noise deployment is a named ablation.
"""

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.policy_learning.checkpointing import completed_policy_run, load_policy
from dl_utils.policy_learning.evaluation import evaluate_fql
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = PROJECT_ROOT / "output/rl/generative_policies/fql_training"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/generative_policies/fql_evaluation"
CHECKPOINT_RUN = None
EPISODES = 12
SEED = 28000
ZERO_NOISE_ABLATION = True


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
        Path("dl_utils/deep_rl/environments.py"),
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
            "zero_noise_ablation": ZERO_NOISE_ABLATION,
            "data_feedback": False,
        },
        sources=sources,
        project_root=PROJECT_ROOT,
        inputs=checkpoints,
    )
    returns, calls, metrics = {}, {}, []
    for checkpoint in tqdm(
        checkpoints, desc="Evaluate FQL policies", unit="checkpoint"
    ):
        models, extra = load_policy(checkpoint)
        recipe = extra["recipe"]
        for zero_noise in (
            (False, True)
            if ZERO_NOISE_ABLATION and recipe["method"] != "gaussian_bc"
            else (False,)
        ):
            evaluation = evaluate_fql(
                models,
                recipe,
                extra["dataset_metadata"],
                seed=SEED + recipe["seed"] * 100,
                episodes=EPISODES,
                zero_noise=zero_noise,
            )
            label = recipe["method"] + (": zero latent noise" if zero_noise else "")
            returns.setdefault(label, []).append([evaluation["mean_return"]])
            calls.setdefault(label, []).append(
                [
                    sum(row["policy_calls"] for row in evaluation["episodes"])
                    / sum(row["environment_steps"] for row in evaluation["episodes"])
                ]
            )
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
    protocol = {
        "unit": "training seed; episode returns averaged first",
        "flow_bc": "all declared Euler steps from fresh Gaussian latent",
        "fql": "one student forward; no critic or teacher at deployment",
        "zero_noise": "inference-only deterministic latent ablation, not a retrained algorithm",
        "selection": "all last-budget checkpoints; no test-based selection",
    }
    save_report(
        output,
        {key: np.asarray(value) for key, value in returns.items()},
        steps=np.array([1]),
        xlabel="Frozen checkpoint evaluation",
        ylabel="Mean real environment return",
        title="Independent fixed-data policy evaluation",
        metadata=protocol,
        name="returns",
    )
    save_report(
        output,
        {key: np.asarray(value) for key, value in calls.items()},
        steps=np.array([1]),
        xlabel="Frozen checkpoint evaluation",
        ylabel="Policy module calls per actual action",
        title="Full flow teacher versus one-step student generation cost",
        metadata=protocol,
        name="generation_cost",
    )
    print(
        f"Saved independent FQL evaluation: {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )


if __name__ == "__main__":
    main()
