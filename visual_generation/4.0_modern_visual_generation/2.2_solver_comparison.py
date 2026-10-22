"""Compare fixed Heun and DPM-Solver++ settings on the same conditional EDM."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.edm import sample_edm
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.solvers import sample_dpmpp
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
SPLIT = "validation"
STEPS = 25


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    size = model.network.sample_size

    def heun(count, labels):
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_edm(model, noise, labels, steps=STEPS)

    def dpmpp(count, labels):
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_dpmpp(model, noise, labels=labels, steps=STEPS)

    loader = make_loader(split=SPLIT)
    output = CHECKPOINT.parent / f"solver_comparison_{SPLIT}"
    evaluate_generation(model, loader, heun, output / "heun", evaluator)
    evaluate_generation(model, loader, dpmpp, output / "dpmpp", evaluator)


if __name__ == "__main__":
    main()
