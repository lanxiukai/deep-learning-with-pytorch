"""Held-out category accuracy, confusion and noise-stratified guidance diagnostics."""

import torch
import torch.nn.functional as F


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
