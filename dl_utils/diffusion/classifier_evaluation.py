"""Prepare the shared category evaluator and measure clean/noisy classifiers."""

import copy
import json

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model, save_model
from dl_utils.diffusion.classifiers import ImageClassifier
from dl_utils.diffusion.data import make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

EPOCHS = 100
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/class_evaluator"
SPLIT = "validation"


@torch.no_grad()
def classifier_metrics(model, loader, device, sde=None):
    was_training = model.training
    model.eval()
    results = {}
    num_classes = model.output.out_features
    for time in [0.001, 0.2, 0.5, 0.9] if model.noisy else [0.0]:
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageClassifier(noisy=False).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = make_loader()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        print(f"Epoch {epoch}: cross_entropy={total_loss / total_examples:.4f}")
        save_model(OUTPUT_DIR / "latest.pth", ema, "class_evaluator")


def evaluate_evaluator():
    """Check the saved evaluator on held-out images and write its metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(OUTPUT_DIR / "latest.pth", device)
    metrics = classifier_metrics(model, make_loader(split=SPLIT), device)
    output = OUTPUT_DIR / f"evaluation_{SPLIT}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps({"split": SPLIT, "metrics": metrics}, indent=2) + "\n"
    )
    print(metrics)
    return metrics


def main():
    train_evaluator()
    evaluate_evaluator()


if __name__ == "__main__":
    main()
