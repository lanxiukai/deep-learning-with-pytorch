"""Sample dit in the frozen codec space and evaluate decoded RGB images.

Run 3.0_dit.py first. CODEC_CHECKPOINT must select the exact
codec used to train that generator; latent_scale comes from CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import load_codec, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import LearnedVarianceDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/dit/latest.pth"
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
STEPS = 50
METHOD = "ddim"
ETA = 0.0  # DDIM only: 0 is deterministic; (0, 1] adds fresh noise.
GUIDANCE = 1.0


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    codec, _ = load_codec(CODEC_CHECKPOINT, device)
    scale = state["latent_scale"]
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    diffusion = LearnedVarianceDiffusion(
        **state.get("diffusion", {"num_steps": state["diffusion_steps"]})
    ).to(device)

    def sample(count, labels):
        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
        )
        latents = diffusion.sample(
            model,
            noise,
            steps=STEPS,
            method=METHOD,
            eta=ETA,
            labels=labels,
            guidance=GUIDANCE,
            clip_x0=None,
        )
        return codec.decode_latent(latents, latent_scale=scale)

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
