"""Train the time-conditioned VP guidance classifier on AFHQv2.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 2.605 M total parameters.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.classifiers import ImageClassifier
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.score_sde import VPSDE
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/noisy_classifier"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
EMA_DECAY = 0.999

# Algorithm configuration
BETA_MIN = 0.1
BETA_MAX = 20.0
TIME_MIN = 1e-3


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = ImageClassifier(noisy=True).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sde = VPSDE(beta_min=BETA_MIN, beta_max=BETA_MAX)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    metrics = TrainingMetrics(
        training_dir,
        {"Cross entropy": ["cross_entropy"], "Classification accuracy": ["accuracy"]},
    )
    with tqdm(
        total=EPOCHS * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                time = TIME_MIN + (1 - TIME_MIN) * torch.rand(
                    len(images), device=device
                )
                noisy = sde.marginal_sample(images, time)[0]
                logits = model(noisy, time * 1000)
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    cross_entropy=loss,
                    accuracy=(logits.argmax(-1) == labels).float().mean(),
                )
                progress.set_postfix(
                    metrics.postfix("cross_entropy", "accuracy"), refresh=False
                )
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "classifier",
                task="noisy_classifier",
                sde={"beta_min": BETA_MIN, "beta_max": BETA_MAX},
                time_min=TIME_MIN,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
