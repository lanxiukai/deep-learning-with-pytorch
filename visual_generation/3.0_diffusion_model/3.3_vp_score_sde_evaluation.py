"""Reverse VP SDE / probability-flow ODE, with optional classifier guidance."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.score_sde import VPSDE, sample_score_model
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/vp/latest.pth"
SPLIT = "validation"
SOLVER = "heun"  # "euler", "heun", or "reverse_sde"
STEPS = 50
GUIDANCE = 0.0  # Positive values use both independently trained classifiers.


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)
    classifier = evaluator = None
    if GUIDANCE:
        classifier, _ = load_model(
            infer_project_root() / "output/diffusion/noisy_classifier/latest.pth",
            device,
        )
        evaluator, _ = load_model(
            infer_project_root() / "output/diffusion/class_evaluator/latest.pth", device
        )
    sde = VPSDE()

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
        )

    evaluate_generation(
        model,
        make_loader(split=SPLIT),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        evaluator,
    )


if __name__ == "__main__":
    main()
