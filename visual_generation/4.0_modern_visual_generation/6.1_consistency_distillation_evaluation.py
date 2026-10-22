"""Generate and evaluate class-conditional consistency_distillation images."""

import torch

from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.modern.checkpoints import load_model
from dl_utils.modern.consistency import sample_consistency

CHECKPOINT = (
    infer_project_root() / "output/diffusion/consistency_distillation/latest.pth"
)
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
SPLIT = "validation"
STEPS = 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        size = model.network.sample_size
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_consistency(model, noise, labels, steps=STEPS)

    evaluate_generation(
        model,
        make_loader(split=SPLIT),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        evaluator,
    )


if __name__ == "__main__":
    main()
