"""Generate images by integrating the learned noise-to-data velocity."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.solvers import sample_velocity
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/cfm/latest.pth"
SPLIT = "validation"
STEPS = 50
SOLVER = "heun"  # "euler" or "heun"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)

    def sample(count, labels):
        noise = torch.randn(
            count, 3, model.sample_size, model.sample_size, device=device
        )
        return sample_velocity(model, noise, steps=STEPS, solver=SOLVER)

    evaluate_generation(
        model,
        make_loader(split=SPLIT),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
    )


if __name__ == "__main__":
    main()
