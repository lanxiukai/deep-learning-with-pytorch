"""Sample dit in the frozen codec space and evaluate decoded RGB images.

Run 3.0_dit.py first. The sibling codec.pth is selected automatically;
an explicit CODEC_CHECKPOINT override must match the training codec exactly.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import (
    checkpoint_reference,
    load_codec,
    load_model,
    validate_latent_codec,
)
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import LearnedVarianceDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/dit/latest.pth"
CODEC_CHECKPOINT = None  # Reuse the immutable codec.pth stored beside the generator.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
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
    codec, _ = load_codec(
        CHECKPOINT.parent / "codec.pth"
        if CODEC_CHECKPOINT is None
        else CODEC_CHECKPOINT,
        device,
        expected=state["codec_reference"],
    )
    validate_latent_codec(model, codec)
    conditional = state["algorithm"]["conditional"]
    if not conditional and GUIDANCE != 1.0:
        raise ValueError(
            "An independently trained unconditional model requires GUIDANCE=1."
        )
    scale = state["latent_scale"]
    evaluator = None
    if conditional and CLASS_EVALUATOR is not None:
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    diffusion = LearnedVarianceDiffusion(**state["diffusion"]).to(device)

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
            labels=labels if conditional else None,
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
        conditional=conditional,
        counted_models={"generator": model, "decoder": codec.decoder},
        metadata={
            "split": SPLIT,
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "codec": codec.checkpoint_reference,
            "sampling": {
                "steps": STEPS,
                "method": METHOD,
                "eta": ETA,
                "guidance": GUIDANCE,
                "latent_clip": None,
                "variance_head_used": METHOD == "ddpm" and state["kind"] == "dit",
            },
            "training_algorithm": state["algorithm"],
        },
    )


if __name__ == "__main__":
    main()
