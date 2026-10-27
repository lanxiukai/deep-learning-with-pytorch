"""Generate images with the conditional DDPM EMA model and CFG."""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/class_conditional_ddpm/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
METHOD = "ddim"
STEPS = 50
ETA = 0.0  # DDIM only: 0 is deterministic; (0, 1] adds fresh noise.
GUIDANCE = 3.0
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        noise = torch.randn(
            count, 3, model.sample_size, model.sample_size, device=device
        )
        return diffusion.sample(
            model,
            noise,
            method=METHOD,
            steps=STEPS,
            eta=ETA,
            labels=labels,
            guidance=GUIDANCE,
        )

    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
        image_size=model.sample_size,
    )
    evaluate_generation(
        model,
        loader,
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
    )


if __name__ == "__main__":
    main()
