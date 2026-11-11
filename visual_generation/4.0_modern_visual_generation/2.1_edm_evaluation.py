"""Generate and evaluate class-conditional edm images.

Run 2.0_edm.py first to create CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.edm import sample_edm
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0
SPLIT = "validation"
STEPS = 50
SOLVER = "heun"


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    recipe = state["algorithm"]
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        size = model.network.sample_size
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_edm(
            model,
            noise,
            labels,
            steps=STEPS,
            solver=SOLVER,
            sigma_min=SIGMA_MIN,
            sigma_max=SIGMA_MAX,
            rho=RHO,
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
        metadata={
            "algorithm": "edm",
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "training_algorithm": recipe,
            "split": SPLIT,
            "sampler": {
                "name": SOLVER,
                "steps": STEPS,
                "sigma_min": SIGMA_MIN,
                "sigma_max": SIGMA_MAX,
                "rho": RHO,
            },
        },
        counted_models={"generator": model},
        conditional=True,
    )


if __name__ == "__main__":
    main()
