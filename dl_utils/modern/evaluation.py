"""Evaluate super-resolution on real or generated low-resolution observations."""

import json

import torch
from torchvision.utils import save_image

from dl_utils.diffusion.data import low_resolution, upsample
from dl_utils.diffusion.evaluation import CleanFeatures, distribution_scores
from dl_utils.modern.kl_autoencoder import PerceptualLoss


@torch.no_grad()
def evaluate_super_resolution(
    model, loader, sample, output_dir, *, low_sampler=None, class_evaluator=None
):
    torch.manual_seed(123)
    device = next(model.parameters()).device
    features = CleanFeatures(device)
    perceptual = PerceptualLoss().to(device) if low_sampler is None else None
    real, fake = [], []
    totals = {"observation_l1": 0.0, "psnr": 0.0, "bicubic_psnr": 0.0, "lpips": 0.0}
    correct = upstream_correct = preserved = count = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        low = (
            low_resolution(images)
            if low_sampler is None
            else low_sampler(len(images), labels)
        )
        generated = sample(low, labels).clamp(-1, 1)
        bicubic = upsample(low, images.shape[-2:]).clamp(-1, 1)
        real.append(features(images))
        fake.append(features(generated))
        totals["observation_l1"] += (
            (low_resolution(generated) - low).abs().flatten(1).mean(1).sum().item()
        )
        if perceptual is not None:
            mse = ((generated - images) / 2).square().flatten(1).mean(1)
            bicubic_mse = ((bicubic - images) / 2).square().flatten(1).mean(1)
            totals["psnr"] += (-10 * mse.clamp_min(1e-12).log10()).sum().item()
            totals["bicubic_psnr"] += (
                (-10 * bicubic_mse.clamp_min(1e-12).log10()).sum().item()
            )
            totals["lpips"] += perceptual(generated, images).sum().item()
        if class_evaluator is not None:
            predicted = class_evaluator(generated).argmax(-1)
            upstream = class_evaluator(bicubic).argmax(-1)
            correct += (predicted == labels).sum().item()
            upstream_correct += (upstream == labels).sum().item()
            preserved += (predicted == upstream).sum().item()
        if count == 0:
            panels = (
                (bicubic, generated, images)
                if low_sampler is None
                else (bicubic, generated)
            )
            save_image(
                torch.stack(panels, 1).flatten(0, 1).float().cpu(),
                output_dir / "samples.png",
                nrow=len(panels),
                normalize=True,
                value_range=(-1, 1),
            )
        count += len(images)
    metrics = {
        **distribution_scores(
            torch.cat(real), torch.cat(fake), full=True, device=device
        ),
        "examples": count,
        "observation_l1": totals["observation_l1"] / count,
        "condition_source": "real_downsample" if low_sampler is None else "generated",
    }
    if low_sampler is None:
        metrics.update(
            {name: totals[name] / count for name in ("psnr", "bicubic_psnr", "lpips")}
        )
    if class_evaluator is not None:
        metrics.update(
            class_accuracy=correct / count,
            low_class_accuracy=upstream_correct / count,
            class_preservation_from_low=preserved / count,
        )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
    return metrics
