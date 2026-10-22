"""Evaluate sr3_cdm with real observations or a generated-condition cascade."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_super_resolution
from dl_utils.diffusion.sr3 import sample_sr3
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/sr3_cdm/latest.pth"
LOW_CHECKPOINT = None  # Set to the separately trained 64px conditional DDPM checkpoint.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
SPLIT = "validation"
STEPS = 50
AUGMENTATION_LEVEL = 0.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(num_steps=state["diffusion_steps"]).to(device)
    evaluator = None
    if CLASS_EVALUATOR is not None:
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    low_sampler = None
    if LOW_CHECKPOINT is not None:
        low_model, low_state = load_model(LOW_CHECKPOINT, device)
        low_diffusion = GaussianDiffusion(**low_state["algorithm"]["diffusion"]).to(
            device
        )

        def generate_low(count, labels):
            size = low_model.sample_size
            noise = torch.randn(count, 3, size, size, device=device)
            return low_diffusion.sample(low_model, noise, labels=labels, steps=50)

        low_sampler = generate_low

    def sample(low, labels):
        size = model.network.sample_size
        noise = torch.randn(len(low), 3, size, size, device=device)
        return sample_sr3(
            model,
            diffusion,
            noise,
            low,
            labels,
            steps=STEPS,
            augmentation_level=AUGMENTATION_LEVEL,
        )

    evaluate_super_resolution(
        model,
        make_loader(split=SPLIT),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        low_sampler=low_sampler,
        class_evaluator=evaluator,
    )


if __name__ == "__main__":
    main()
