"""One held-out evaluation with FID/KID, category accuracy and sample images."""

import json

import torch
from torchvision.utils import save_image

from dl_utils.diffusion.quality import CleanFeatures, distribution_scores


@torch.no_grad()
def evaluate_generation(model, loader, sample, output_dir, class_evaluator=None):
    torch.manual_seed(123)
    device = next(model.parameters()).device
    features = CleanFeatures(device)
    real, fake, pictures = [], [], []
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        generated = sample(len(images), labels).clamp(-1, 1)
        real.append(features(images))
        fake.append(features(generated))
        if total < 64:
            pictures.append(generated[: 64 - total].cpu())
        if class_evaluator is not None:
            correct += (class_evaluator(generated).argmax(-1) == labels).sum().item()
        total += len(images)
    metrics = distribution_scores(
        torch.cat(real), torch.cat(fake), full=True, device=device
    )
    metrics["examples"] = total
    if class_evaluator is not None:
        metrics["class_accuracy"] = correct / total
    output_dir.mkdir(parents=True, exist_ok=True)
    save_image(
        torch.cat(pictures).float(),
        output_dir / "samples.png",
        normalize=True,
        value_range=(-1, 1),
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
    return metrics
