"""Sample imf in the frozen codec space and evaluate decoded RGB images.

Run 7.0_improved_mean_flow.py first. Evaluation defaults to its bundled codec.pth.
An explicit CODEC_CHECKPOINT must match that snapshot; scale comes from CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import load_codec, load_model, validate_latent_codec
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.flow_matching import sample_imf
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/imf/latest.pth"
CODEC_CHECKPOINT = None  # Default to the frozen codec.pth beside this generator.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
STEPS = 1
GUIDANCE = 1.0
GUIDANCE_LOWER = 0.0
GUIDANCE_UPPER = 1.0


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    codec, _ = load_codec(
        CODEC_CHECKPOINT or CHECKPOINT.parent / "codec.pth",
        device,
        expected=state["codec_reference"],
    )
    validate_latent_codec(model, codec)
    scale = state["latent_scale"]
    recipe = state["algorithm"]
    objective = recipe["objective"]
    if not objective["guidance_enabled"] and (
        GUIDANCE != 1 or GUIDANCE_LOWER != 0 or GUIDANCE_UPPER != 1
    ):
        raise ValueError("This checkpoint was trained as the no-guidance baseline.")
    if not 1 <= GUIDANCE <= objective["max_guidance"]:
        raise ValueError("GUIDANCE lies outside this checkpoint's training range.")
    if not (
        0 <= GUIDANCE_LOWER <= objective["guidance_lower_max"]
        and objective["guidance_upper_min"] <= GUIDANCE_UPPER <= 1
    ):
        raise ValueError(
            "The requested guidance interval lies outside training coverage."
        )
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
        )
        latents = sample_imf(
            model,
            noise,
            labels,
            steps=STEPS,
            omega=GUIDANCE,
            lower=GUIDANCE_LOWER,
            upper=GUIDANCE_UPPER,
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
        metadata={
            "algorithm": recipe,
            "split": SPLIT,
            "sampling": {
                "solver": "mean_velocity_mapping",
                "steps": STEPS,
                "guidance": GUIDANCE,
                "guidance_lower": GUIDANCE_LOWER,
                "guidance_upper": GUIDANCE_UPPER,
                "jvp_during_sampling": False,
                "auxiliary_head_during_sampling": False,
            },
            "codec_reference": state["codec_reference"],
        },
        counted_models={"generator": model, "decoder": codec.decoder},
        conditional=True,
    )


if __name__ == "__main__":
    main()
