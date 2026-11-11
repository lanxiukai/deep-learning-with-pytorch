"""Train boundary-reuse iMF in FP32, then enable controlled recipe increments.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
The baseline uses no auxiliary head, no adaptive weighting and no guidance.
Use separate OUTPUT_DIR values for auxiliary-head, guidance and token controls.

First train 1.0_kl_autoencoder.py, then select its weights in CODEC_CHECKPOINT.
Training freezes that snapshot as codec.pth beside the generator checkpoint.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion import checkpoints as checkpoint_io
from dl_utils.diffusion.checkpoints import load_codec, save_model, snapshot_checkpoint
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.flow_matching import (
    ImfObjectiveOptions,
    ImprovedMeanFlow,
    imf_loss,
)
from dl_utils.diffusion.training import TrainingRun
from dl_utils.diffusion.transformer import TransformerBackboneConfig
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/imf"
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
RESUME_FROM = None
MODEL_CONFIG: TransformerBackboneConfig = {
    "dim": 384,
    "depth": 12,
    "heads": 6,
    "patch_size": 2,
}

# Algorithm configuration
AUXILIARY_HEAD = False
CONDITIONING = "adaln"  # Compare "tokens" with the same data and optimizer budget.
GUIDANCE_ENABLED = False
LABEL_DROPOUT = 0.0  # A guided rerun can use 0.1 to train the null condition.
EQUAL_TIME_PROBABILITY = 0.5
FULL_INTERVAL_PROBABILITY = 0.5
MAX_GUIDANCE = 5.0
GUIDANCE_LOWER_MAX = 0.3
GUIDANCE_UPPER_MIN = 0.7
ADAPTIVE_EPSILON = 1e-3
ADAPTIVE_EXPONENT = 0.0  # p=0 is ordinary squared error; compare p=0.5 separately.
AUXILIARY_WEIGHT = 0.0  # Set a positive value when AUXILIARY_HEAD=True.
TIME_DISTRIBUTION = "logit_normal"
TIME_MEAN = 0.0
TIME_STD = 1.0
TIME_SHIFT = 1.0
TIME_EMBEDDING_SCALE = 1000.0


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = ImprovedMeanFlow(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=codec.latent_channels,
        auxiliary_head=AUXILIARY_HEAD,
        conditioning=CONDITIONING,
        time_embedding_scale=TIME_EMBEDDING_SCALE,
        **MODEL_CONFIG,
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    objective: ImfObjectiveOptions = {
        "label_dropout": LABEL_DROPOUT,
        "equal_time_probability": EQUAL_TIME_PROBABILITY,
        "full_interval_probability": FULL_INTERVAL_PROBABILITY,
        "guidance_enabled": GUIDANCE_ENABLED,
        "max_guidance": MAX_GUIDANCE,
        "guidance_lower_max": GUIDANCE_LOWER_MAX,
        "guidance_upper_min": GUIDANCE_UPPER_MIN,
        "adaptive_epsilon": ADAPTIVE_EPSILON,
        "adaptive_exponent": ADAPTIVE_EXPONENT,
        "auxiliary_weight": AUXILIARY_WEIGHT,
        "time_distribution": TIME_DISTRIBUTION,
        "time_mean": TIME_MEAN,
        "time_std": TIME_STD,
        "time_shift": TIME_SHIFT,
    }
    if AUXILIARY_HEAD and AUXILIARY_WEIGHT <= 0:
        raise ValueError("AUXILIARY_HEAD requires positive AUXILIARY_WEIGHT.")
    if GUIDANCE_ENABLED and not 0 < LABEL_DROPOUT < 1:
        raise ValueError(
            "Guided training requires 0 < LABEL_DROPOUT < 1 for both branches."
        )
    recipe = {
        "task": "imf",
        "path": "linear_data_to_noise",
        "prediction": "mean_velocity",
        "jvp_direction": "auxiliary_head" if AUXILIARY_HEAD else "boundary_reuse",
        "model_config": model.config(),
        "objective": objective,
        "codec": codec.checkpoint_reference,
        "data": checkpoint_io.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "latent_scale": scale,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "augment": HORIZONTAL_FLIP,
        "optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
    }
    snapshot_checkpoint(
        CODEC_CHECKPOINT, OUTPUT_DIR / "codec.pth", expected=codec.checkpoint_reference
    )
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Adaptively weighted objective": ["loss"],
            "Unweighted velocity errors": ["main_mse", "auxiliary_mse"],
            "Boundary and finite-interval errors": ["equal_time_mse", "interval_mse"],
            "Stopped input JVP magnitude": ["jvp_rms"],
        },
    )
    run.restore_metrics(metrics)
    step = run.state.get("step", 0)
    with tqdm(
        total=(EPOCHS - run.start_epoch) * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(run.start_epoch + 1, EPOCHS + 1):
            model.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                with torch.no_grad():
                    clean = codec.encode_latent(images, latent_scale=scale)
                # The helper differentiates inputs, stops JVP/target gradients,
                # and directly supervises the auxiliary head only when enabled.
                per_image, details = imf_loss(
                    model,
                    clean,
                    labels,
                    **objective,
                    return_details=True,
                )
                loss = per_image.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    loss=loss,
                    main_mse=details["main_mse"].mean(),
                    auxiliary_mse=details["auxiliary_mse"].mean(),
                    jvp_rms=details["jvp_rms"].mean(),
                )
                equal = details["r"] == details["t"]
                for name, selected in (
                    ("equal_time_mse", equal),
                    ("interval_mse", ~equal),
                ):
                    metrics.add_totals(
                        name,
                        details["main_mse"][selected].detach().sum().item(),
                        selected.sum().item(),
                    )
                progress.set_postfix(metrics.postfix("loss", "main_mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "imf",
                latent_scale=scale,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
                codec_reference=codec.checkpoint_reference,
                algorithm=recipe,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step)


if __name__ == "__main__":
    main()
