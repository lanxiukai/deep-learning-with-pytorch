"""Sample sit_repa in the frozen codec space and evaluate decoded RGB images.

Run 4.2_sit_repa.py first. Evaluation defaults to its bundled codec.pth.
An explicit CODEC_CHECKPOINT must match that snapshot; scale comes from CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch

from dl_utils.diffusion.checkpoints import load_codec, load_model, validate_latent_codec
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.flow_matching import sample_sit
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/sit_repa/latest.pth"
CODEC_CHECKPOINT = None  # Default to the frozen codec.pth beside this generator.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
STEPS = 50
SOLVER = "heun"
GUIDANCE = 1.0
SDE_DIFFUSION = 0.2
SDE_ENDPOINT = 1e-3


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
    time_scale = recipe["time_embedding_scale"]
    evaluator, _ = load_model(CLASS_EVALUATOR, device)

    def sample(count, labels):
        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
        )
        latents = sample_sit(
            model,
            noise,
            labels=labels,
            steps=STEPS,
            solver=SOLVER,
            guidance=GUIDANCE,
            sde_diffusion=SDE_DIFFUSION,
            sde_endpoint=SDE_ENDPOINT,
            time_embedding_scale=time_scale,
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
                "solver": SOLVER,
                "steps": STEPS,
                "guidance": GUIDANCE,
                "sde_diffusion": SDE_DIFFUSION,
                "sde_endpoint": SDE_ENDPOINT,
                "sde_final_step": "clean_prediction",
                "time_embedding_scale": time_scale,
            },
            "codec_reference": state["codec_reference"],
        },
        counted_models={"generator": model, "decoder": codec.decoder},
        conditional=True,
    )


if __name__ == "__main__":
    main()
