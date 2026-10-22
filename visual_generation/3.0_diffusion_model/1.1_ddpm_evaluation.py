"""Sample a trained DDPM with ancestral DDPM or deterministic DDIM."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/ddpm/latest.pth"
SPLIT = "validation"
METHOD = "ddim"
STEPS = 50


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)

    def sample(count, labels):
        noise = torch.randn(
            count, 3, model.sample_size, model.sample_size, device=device
        )
        return diffusion.sample(model, noise, method=METHOD, steps=STEPS)

    loader = make_loader(split=SPLIT, image_size=model.sample_size)
    evaluate_generation(
        model, loader, sample, CHECKPOINT.parent / f"evaluation_{SPLIT}"
    )


if __name__ == "__main__":
    main()
