"""Clean/noisy image classifiers, shared evaluator training and held-out metrics."""

import copy
import json

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model, save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.reporting import save_classifier_panels
from dl_utils.diffusion.unet import SinusoidalTimeEmbedding, TimeResidualBlock
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema


class ImageClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, width=64, noisy=False):
        super().__init__()
        self._config = {"num_classes": num_classes, "width": width, "noisy": noisy}
        self.noisy = noisy
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(width), nn.Linear(width, 4 * width), nn.SiLU()
        )
        self.input = nn.Conv2d(3, width, 3, padding=1)
        widths = [width, width * 2, width * 4, width * 4]
        self.blocks = nn.ModuleList(
            [
                TimeResidualBlock(a, b, 4 * width)
                for a, b in zip([width] + widths[:-1], widths)
            ]
        )
        self.output = nn.Linear(widths[-1], num_classes)

    def config(self):
        return self._config

    def forward(self, images, time=None):
        if time is None:
            time = torch.zeros(len(images), device=images.device)
        embedding = self.time(time)
        x = self.input(images)
        for block in self.blocks:
            x = torch.nn.functional.avg_pool2d(block(x, embedding), 2)
        return self.output(x.mean((-2, -1)))


EPOCHS = 100
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/class_evaluator"
SPLIT = "validation"


@torch.no_grad()
def classifier_metrics(
    model, loader, device, sde=None, *, noise_times=(0.001, 0.2, 0.5, 0.9), seed=123
):
    torch.manual_seed(seed)
    was_training = model.training
    model.eval()
    results = {}
    num_classes = model.output.out_features
    times = noise_times if model.noisy else (0.0,)
    with tqdm(
        total=len(times) * len(loader),
        desc="Classifier evaluation",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for time in times:
            confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
            total, loss_sum = 0, 0.0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                t = torch.full((len(images),), time, device=device)
                if model.noisy:
                    images = sde.marginal_sample(images, t)[0]
                logits = model(images, t * 1000).float()
                loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
                predicted = logits.argmax(-1)
                confusion += torch.bincount(
                    (labels * num_classes + predicted).cpu(), minlength=num_classes**2
                ).reshape(num_classes, num_classes)
                total += len(images)
                progress.set_postfix(
                    cross_entropy=f"{loss_sum / total:.4f}",
                    accuracy=f"{confusion.diag().sum().item() / total:.4f}",
                    refresh=False,
                )
                progress.update(1)
            per_class = confusion.diag() / confusion.sum(1).clamp_min(1)
            results[str(time)] = {
                "cross_entropy": loss_sum / total,
                "accuracy": confusion.diag().sum().item() / total,
                "macro_accuracy": per_class.mean().item(),
                "per_class_accuracy": per_class.tolist(),
                "confusion": confusion.tolist(),
                "examples": total,
            }
    model.train(was_training)
    return results


def train_evaluator():
    """Train the independent clean-image classifier and save its EMA weights."""
    torch.manual_seed(42)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageClassifier(noisy=False).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = make_loader()
    metrics = TrainingMetrics(
        training_dir, {"Cross entropy": ["cross_entropy"], "Accuracy": ["accuracy"]}
    )
    with tqdm(
        total=EPOCHS * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            metrics.reset()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, 0.999)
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
                OUTPUT_DIR / "latest.pth", ema, "classifier", task="class_evaluator"
            )


def evaluate_evaluator():
    """Check the saved evaluator on held-out images and write its metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(OUTPUT_DIR / "latest.pth", device)
    output = OUTPUT_DIR / f"evaluation_{SPLIT}"
    reset_dir(output)
    metrics = classifier_metrics(model, make_loader(split=SPLIT), device)
    (output / "metrics.json").write_text(
        json.dumps({"split": SPLIT, "metrics": metrics}, indent=2) + "\n"
    )
    save_classifier_panels(metrics, output)
    return metrics


def main():
    train_evaluator()
    evaluate_evaluator()


if __name__ == "__main__":
    main()
