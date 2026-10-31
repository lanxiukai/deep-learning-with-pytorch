"""Evaluate sr_regression with real observations or a generated-condition cascade.

Run 5.0_sr_regression.py first. LOW_CHECKPOINT=None uses real downsampled
observations. For a generated-condition cascade, train the foundation lesson
2.0_class_conditional_ddpm.py with IMAGE_SIZE=64 and a separate OUTPUT_DIR,
then set LOW_CHECKPOINT to its ema.pth. When CLASS_EVALUATOR is set, train it
first with classifiers.train_evaluator() using caller-owned settings.
"""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader, upsample
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_super_resolution
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/sr_regression/latest.pth"
LOW_CHECKPOINT = None  # Set to the separately trained 64px conditional DDPM checkpoint.
CLASS_EVALUATOR = None
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 16
SPLIT = "validation"
LOW_STEPS = 50
LOW_METHOD = "ddim"
LOW_ETA = 0.0  # Low-resolution DDIM only: 0 is deterministic; (0, 1] adds noise.
LOW_GUIDANCE = 1.0


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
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
            return low_diffusion.sample(
                low_model,
                noise,
                labels=labels,
                steps=LOW_STEPS,
                method=LOW_METHOD,
                eta=LOW_ETA,
                guidance=LOW_GUIDANCE,
            )

        low_sampler = generate_low

    def sample(low, labels):
        size = model.sample_size
        return model(upsample(low, (size, size)), torch.zeros(len(low), device=device))

    evaluate_super_resolution(
        model,
        make_loader(
            root=evaluation_data_root(state, DATA_DIR),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            split=SPLIT,
        ),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        low_sampler=low_sampler,
        class_evaluator=evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
    )


if __name__ == "__main__":
    main()
