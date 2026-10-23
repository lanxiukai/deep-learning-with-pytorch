"""Generate and evaluate class-conditional dmd2 images."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.distillation import student_rollout
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/dmd2/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    sigmas = torch.tensor(state["student_sigmas"], device=device)

    def sample(count, labels):
        size = model.network.sample_size
        noise = torch.randn(count, 3, size, size, device=device)
        return student_rollout(model, noise, labels, sigmas)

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
