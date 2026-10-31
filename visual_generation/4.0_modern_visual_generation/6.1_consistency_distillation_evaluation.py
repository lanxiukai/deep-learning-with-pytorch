"""Generate and evaluate class-conditional consistency_distillation images.

Run 6.0_consistency_distillation.py first to create CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.edm import sample_consistency
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = (
    infer_project_root() / "output/diffusion/consistency_distillation/latest.pth"
)
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
STEPS = 1


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        size = model.network.sample_size
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_consistency(model, noise, labels, steps=STEPS)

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
