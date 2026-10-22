"""Sample a trained conditional DDPM with CFG."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/class_conditional_ddpm/latest.pth"
SPLIT = "validation"
METHOD = "ddim"
STEPS = 50
GUIDANCE = 3.0
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        noise = torch.randn(
            count, 3, model.sample_size, model.sample_size, device=device
        )
        return diffusion.sample(
            model, noise, method=METHOD, steps=STEPS, labels=labels, guidance=GUIDANCE
        )

    loader = make_loader(split=SPLIT, image_size=model.sample_size)
    evaluate_generation(
        model, loader, sample, CHECKPOINT.parent / f"evaluation_{SPLIT}", evaluator
    )


if __name__ == "__main__":
    main()
