"""Classifier models and reusable routines configured explicitly by callers."""

import copy
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model, save_model
from dl_utils.diffusion.data import NUM_CLASSES
from dl_utils.diffusion.reporting import save_classifier_panels
from dl_utils.diffusion.unet import (
    SinusoidalTimeEmbedding,
    TimeResidualBlock,
    group_count,
)
from dl_utils.filesystem.directories import reset_dir
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema


class ResidualBlock(nn.Module):
    """Image residual block without time conditioning; preserve spatial size."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs):
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(inputs)


class ImageClassifier(nn.Module):
    """Classify clean RGB images with plain blocks; noisy=True enables time conditioning."""

    def __init__(self, num_classes=NUM_CLASSES, width=64, noisy=False):
        super().__init__()
        self._config = {"num_classes": num_classes, "width": width, "noisy": noisy}
        self.noisy = noisy
        self.time = (
            nn.Sequential(
                SinusoidalTimeEmbedding(width),
                nn.Linear(width, 4 * width),
                nn.SiLU(),
            )
            if noisy
            else None
        )
        self.input = nn.Conv2d(3, width, 3, padding=1)
        widths = [width, width, width * 2, width * 4, width * 4]
        self.blocks = nn.ModuleList(
            [
                TimeResidualBlock(a, b, 4 * width) if noisy else ResidualBlock(a, b)
                for a, b in itertools.pairwise(widths)
            ]
        )
        self.output = nn.Linear(widths[-1], num_classes)

    def config(self):
        return self._config

    def forward(self, images, time=None):
        # images: clean or noisy
        embedding = None
        if self.noisy:
            if time is None:
                time = torch.zeros(len(images), device=images.device)
            embedding = self.time(time)
        x = self.input(images)
        for block in self.blocks:
            x = block(x, embedding) if self.noisy else block(x)
            x = F.avg_pool2d(x, 2)
        # (B, 256, 8, 8) -> (B, 256) -> (B, num_classes)
        return self.output(x.mean((-2, -1)))


@torch.no_grad()
def classifier_metrics(model, loader, device, sde=None, *, noise_times, seed):
    """Measure held-out classification with metric accumulation on the given device.

    Only progress display and returned Python values read results back to the host.
    """
    torch.manual_seed(seed)
    was_training = model.training
    model.eval()
    results = {}
    num_classes = model.output.out_features
    times = noise_times if model.noisy else (0.0,)
    with tqdm(
        total=len(times) * len(loader),
        desc="Evaluation",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for time in times:
            progress.set_description(f"Evaluation | t={time:g}", refresh=False)
            confusion = torch.zeros(
                num_classes, num_classes, dtype=torch.long, device=device
            )
            total = 0
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                if model.noisy:
                    if sde is None:
                        raise ValueError(
                            "An SDE is required to evaluate a noisy classifier."
                        )
                    batch_t = torch.full((len(images),), time, device=device)
                    images = sde.q_sample(images, batch_t)[0]
                    logits = model(images, batch_t * 1000)
                else:
                    logits = model(images)
                logits = logits.float()
                loss_sum += F.cross_entropy(logits, labels, reduction="sum")
                predicted = logits.argmax(-1)
                confusion += torch.bincount(
                    labels * num_classes + predicted, minlength=num_classes**2
                ).reshape(num_classes, num_classes)
                total += len(images)
                progress.set_postfix(
                    cross_entropy=f"{(loss_sum / total).item():.4f}",
                    accuracy=f"{(confusion.diag().sum().double() / total).item():.4f}",
                    refresh=False,
                )
                progress.update(1)
            per_class = confusion.diag() / confusion.sum(1).clamp_min(1)
            results[str(time)] = {
                "cross_entropy": (loss_sum / total).item(),
                "accuracy": (confusion.diag().sum().double() / total).item(),
                "per_class_accuracy": per_class.tolist(),
                "confusion": confusion.tolist(),
                "examples": total,
            }
    model.train(was_training)
    return results


def train_evaluator(
    model,
    loader,
    device,
    *,
    epochs,
    learning_rate,
    weight_decay,
    ema_decay,
    seed,
    output_dir,
    data_root,
    augment,
):
    """Train a clean-image evaluator using caller-owned objects and configuration.

    The caller constructs the model and training loader, and supplies every run
    setting. Return the saved EMA checkpoint path, which other callers may reuse.
    """
    torch.manual_seed(seed)
    output_dir = Path(output_dir)
    training_dir = output_dir / "training"
    reset_dir(training_dir)
    model = model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    metrics = TrainingMetrics(
        training_dir, {"Cross entropy": ["cross_entropy"], "Accuracy": ["accuracy"]}
    )
    checkpoint = output_dir / "latest.pth"
    with tqdm(
        total=epochs * len(loader),
        desc=f"Training | Epoch 1/{epochs}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(1, epochs + 1):
            model.train()
            metrics.reset()
            progress.set_description(
                f"Training | Epoch {epoch}/{epochs}", refresh=False
            )
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, ema_decay)
                metrics.update(
                    len(images),
                    cross_entropy=loss,
                    accuracy=(logits.argmax(-1) == labels).float().mean(),
                )
                progress.set_postfix(
                    metrics.postfix("cross_entropy", "accuracy"), refresh=False
                )
                progress.update(1)
            metrics.save(epoch)
            save_model(
                checkpoint,
                ema,
                "classifier",
                task="class_evaluator",
                data_root=data_root,
                augment=augment,
            )
    return checkpoint


def evaluate_evaluator(
    checkpoint,
    loader,
    device,
    *,
    output_dir,
    split,
    noise_times,
    seed,
    sde=None,
):
    """Evaluate saved classifier weights using the caller's loader and settings."""
    model, _ = load_model(checkpoint, device)
    output = Path(output_dir)
    reset_dir(output)
    metrics = classifier_metrics(
        model, loader, device, sde, noise_times=noise_times, seed=seed
    )
    (output / "metrics.json").write_text(
        json.dumps({"split": split, "metrics": metrics}, indent=2) + "\n"
    )
    save_classifier_panels(metrics, output)
    return metrics
