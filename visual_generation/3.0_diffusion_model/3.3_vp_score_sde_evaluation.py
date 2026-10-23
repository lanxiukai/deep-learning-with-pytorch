"""Reverse VP SDE / probability-flow ODE, with optional classifier guidance."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.score_sde import VPSDE, sample_score_model
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/vp/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
SOLVER = "heun"  # "euler", "heun", or "reverse_sde"
STEPS = 50
CLASSIFIER_CHECKPOINT = (
    infer_project_root() / "output/diffusion/noisy_classifier/latest.pth"
)
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
GUIDANCE = 0.0  # Positive values use both independently trained classifiers.


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    classifier = evaluator = None
    if GUIDANCE:
        classifier, _ = load_model(
            CLASSIFIER_CHECKPOINT,
            device,
        )
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    sde = VPSDE(**state["algorithm"].get("sde", {}))

    def sample(count, labels):
        noise = torch.randn(
            count, 3, model.sample_size, model.sample_size, device=device
        )
        return sample_score_model(
            model,
            sde,
            noise,
            steps=STEPS,
            solver=SOLVER,
            classifier=classifier,
            labels=labels,
            guidance=GUIDANCE,
            time_min=state["algorithm"].get("time_min", 1e-3),
        )

    evaluate_generation(
        model,
        make_loader(
            root=evaluation_data_root(state, DATA_DIR),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            split=SPLIT,
        ),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
    )


if __name__ == "__main__":
    main()
