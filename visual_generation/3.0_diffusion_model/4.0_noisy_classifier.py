"""Train the time-conditioned VP guidance classifier on AFHQv2.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 5.518 M total parameters.

The first 80 epochs use uniform noise times. The final 10 epochs mix about
10% clean images at time zero with 90% uniform noise times. Training means
reflect this mixed distribution; held-out time-zero accuracy measures clean
image classification separately.

The noisy/ subdirectory keeps ema.pth, training.pth and training/metrics.{csv,png}.
Cross entropy and accuracy are also grouped by sampled noise time.
Before training, noisy/training/noise_schedule.png shows the VP coefficients.
RESUME_FROM restores full training state and resumes from the next epoch.
After training, evaluate the saved EMA classifier on held-out real images.
classifier_evaluation_<split>/ saves cross entropy, accuracy and confusion plots;
time zero uses original images, while positive times use VP-noised images.
Training and evaluation each use one separate progress bar.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.classifiers import ImageClassifier, evaluate_evaluator
from dl_utils.diffusion.data import CLASSES, NUM_CLASSES, make_loader
from dl_utils.diffusion.reporting import save_vp_noise_schedule, update_time_bins
from dl_utils.diffusion.vp_sde import VPSDE
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.runtime.randomness import set_seed
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema
from dl_utils.training.session import TrainingSession

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/classifiers"

# Data configuration
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42
WIDTH = 64
BLOCKS_PER_STAGE = 2

# Training configuration
EPOCHS = 90
LEARNING_RATE = 2e-4
# Keep 2e-4 through epoch 90; apply the factor from epoch 91 onward.
LR_DECAY_EPOCH = 90
LR_DECAY_FACTOR = 0.25
WEIGHT_DECAY = 0.01
EMA_DECAY = 0.999
# Optional: resume from OUTPUT_DIR / "noisy/training.pth".
RESUME_FROM = None

# Algorithm configuration
BETA_MIN = 0.1
# Match the score model's VP schedule in 3.0_vp_sde.py.
BETA_MAX = 14.5
TIME_MIN = 1e-3
# Must match the classifier evaluation and guidance time scale.
TIME_EMBEDDING_SCALE = 1000.0
# Optional clean examples after this epoch; remaining times stay uniform.
CLEAN_PROBABILITY = 0.1
CLEAN_START_EPOCH = 80

# Post-training evaluation configuration
EVALUATION_SPLIT = "validation"
EVALUATION_NOISE_TIMES = (0.0, 0.001, 0.2, 0.5, 0.9)
EVALUATION_SEED = 123


def _training_config(model, sde_config):
    """Record the recipe and label mapping required for epoch-boundary recovery."""
    return {
        "task": "noisy_classifier",
        "model_config": model.config(),
        "data_root": str(DATA_DIR),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "horizontal_flip": HORIZONTAL_FLIP,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "lr_decay_epoch": LR_DECAY_EPOCH,
        "lr_decay_factor": LR_DECAY_FACTOR,
        "lr_schedule": "constant" if LR_DECAY_FACTOR == 1.0 else "step",
        "weight_decay": WEIGHT_DECAY,
        "ema_decay": EMA_DECAY,
        "class_names": list(CLASSES),
        "sde": sde_config,
        "time_min": TIME_MIN,
        "clean_probability": CLEAN_PROBABILITY,
        "clean_start_epoch": CLEAN_START_EPOCH,
    }


def main():
    if not 0 <= CLEAN_PROBABILITY <= 1 or CLEAN_START_EPOCH < 0:
        raise ValueError(
            "Clean probability must be in [0, 1] and start epoch nonnegative."
        )
    if EVALUATION_SPLIT not in ("validation", "test"):
        raise ValueError("EVALUATION_SPLIT must be validation or test.")
    set_seed(SEED)
    model_dir = OUTPUT_DIR / "noisy"
    training_dir = model_dir / "training"
    device = try_gpu()
    model = ImageClassifier(
        num_classes=NUM_CLASSES,
        width=WIDTH,
        noisy=True,
        blocks_per_stage=BLOCKS_PER_STAGE,
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sde_config = {"beta_min": BETA_MIN, "beta_max": BETA_MAX}
    sde = VPSDE(**sde_config)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    metrics = TrainingMetrics(
        training_dir,
        {
            "Cross entropy": ["cross_entropy"],
            "Cross entropy by noise time": [
                "cross_entropy_early",
                "cross_entropy_middle",
                "cross_entropy_late",
            ],
            "Classification accuracy": ["accuracy"],
            "Accuracy by noise time": [
                "accuracy_early",
                "accuracy_middle",
                "accuracy_late",
            ],
        },
    )
    session = TrainingSession(
        training_dir,
        total_epochs=EPOCHS,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        checkpoint_every_epochs=1,
        checkpoint_dir=model_dir,
        checkpoint_name="training.pth",
        metadata=_training_config(model, sde_config),
    )
    start_epoch, state = session.start(
        RESUME_FROM,
        initial_state={"history": metrics.history, "global_step": 0},
    )
    metrics.history = state["history"]
    save_vp_noise_schedule(sde, training_dir / "noise_schedule.png", time_min=TIME_MIN)
    with tqdm(
        total=EPOCHS * len(loader),
        initial=state["global_step"],
        desc=f"Training | Epoch {min(start_epoch, EPOCHS)}/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            learning_rate = LEARNING_RATE * (
                LR_DECAY_FACTOR if epoch > LR_DECAY_EPOCH else 1.0
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            progress.set_description(
                f"Training | Epoch {epoch}/{EPOCHS}", refresh=False
            )
            metrics.reset()
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                time = TIME_MIN + (1 - TIME_MIN) * torch.rand(
                    len(images), device=device
                )
                if epoch > CLEAN_START_EPOCH and CLEAN_PROBABILITY > 0:
                    clean = torch.rand(len(images), device=device) < CLEAN_PROBABILITY
                    time[clean] = 0
                noisy = sde.q_sample(images, time)[0]
                logits = model(noisy, time * TIME_EMBEDDING_SCALE)
                per_image_loss = F.cross_entropy(logits, labels, reduction="none")
                correct = (logits.argmax(-1) == labels).float()
                loss = per_image_loss.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    cross_entropy=loss,
                    accuracy=correct,
                )
                update_time_bins(metrics, per_image_loss, time, "cross_entropy")
                update_time_bins(metrics, correct, time, "accuracy")
                progress.set_postfix(
                    metrics.postfix("cross_entropy", "accuracy"), refresh=False
                )
                state["global_step"] += 1
                progress.update(1)
            save_model(
                model_dir / "ema.pth",
                ema,
                "classifier",
                task="noisy_classifier",
                sde=sde_config,
                time_min=TIME_MIN,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)
            session.checkpoint(epoch, state)

    evaluate_evaluator(
        model_dir / "ema.pth",
        make_loader(
            root=DATA_DIR,
            split=EVALUATION_SPLIT,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            image_size=IMAGE_SIZE,
            augment=False,
            shuffle=False,
        ),
        device,
        output_dir=model_dir / f"classifier_evaluation_{EVALUATION_SPLIT}",
        split=EVALUATION_SPLIT,
        noise_times=EVALUATION_NOISE_TIMES,
        seed=EVALUATION_SEED,
        sde=sde,
    )


if __name__ == "__main__":
    main()
