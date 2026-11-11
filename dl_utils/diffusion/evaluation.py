"""Shared RGB features, distribution metrics and generation/SR evaluation."""

import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from dl_utils.diffusion.data import low_resolution, upsample
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.evaluation.distribution_metrics import feature_precision_recall
from dl_utils.filesystem.directories import reset_dir
from dl_utils.plot.curves import save_metric_summary


def prepare_evaluation_dir(output_dir):
    """Keep the requested directory as the latest report and archive completed runs."""
    output_dir = Path(output_dir)
    resolved, working = output_dir.resolve(), Path.cwd().resolve()
    if output_dir.is_symlink() or resolved == working or resolved in working.parents:
        raise ValueError("Evaluation output must be a dedicated, nonsymlink directory.")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Evaluation output must be a directory, not an existing file.")
    completed = any(
        (output_dir / name).exists()
        for name in ("metrics.json", "metrics.png", "protocol.json")
    )
    if completed:
        number = 1
        archive = output_dir.with_name(f"{output_dir.name}.run-{number:03d}")
        while archive.exists() or archive.is_symlink():
            number += 1
            archive = output_dir.with_name(f"{output_dir.name}.run-{number:03d}")
        output_dir.rename(archive)
    reset_dir(output_dir)
    return output_dir


class SamplingCost:
    """Count actual per-example forwards; time sampling separately from scoring."""

    def __init__(self, models, device):
        self.models, self.device = dict(models), torch.device(device)
        self.counts = dict.fromkeys(self.models, 0)
        self.batches, self.handles = [], []
        self.sampling = False

    def __enter__(self):
        for name, model in self.models.items():

            def count(_model, args, name=name):
                if self.sampling:
                    self.counts[name] += len(args[0])

            self.handles.append(model.register_forward_pre_hook(count))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def sample(self, function, *args):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        self.sampling = True
        try:
            output = function(*args)
        finally:
            self.sampling = False
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.batches.append((len(output), perf_counter() - start))
        return output

    def report(self, examples):
        seconds = sum(seconds for _, seconds in self.batches)
        later_examples = sum(count for count, _ in self.batches[1:])
        later_seconds = sum(seconds for _, seconds in self.batches[1:])
        return {
            "network_evaluations_per_image": {
                name: count / examples for name, count in self.counts.items()
            },
            "sampling_seconds": seconds,
            "seconds_per_image": seconds / examples,
            "first_batch_seconds": self.batches[0][1],
            "batch_sizes": [count for count, _ in self.batches],
            "later_batches_images_per_second": (
                later_examples / later_seconds if later_seconds > 0 else None
            ),
            "timing_scope": "sampling, optional upstream generation and decode; excludes features and file IO",
            "timing_protocol": "first batch reported separately; subsequent batches observed without extra warmup",
            "nfe_definition": "one network forward for one image; CFG branches counted separately; decoder reported separately",
            "device": str(self.device),
        }


def _save_protocol(output_dir, metadata, cost, *, examples, seed, conditional):
    report = {
        "configuration": metadata or {},
        "seed": seed,
        "examples": examples,
        "conditional": conditional,
        "sampling_seed_policy": "torch.manual_seed(seed + zero-based batch index) before each batch",
        "feature_protocol": "Clean-FID clean Inception; rounded RGB uint8",
        "output_range": [-1, 1],
        "sampling": cost.report(examples),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )


def _save_class_metrics(output_dir, real, fake, labels, predictions, *, seed, device):
    """Per-class KID/coverage avoids treating mixed-class quality as class fidelity."""
    results = {}
    for label in labels.unique(sorted=True).tolist():
        selected = labels == label
        count = int(selected.sum())
        values: dict[str, int | float] = {"examples": count}
        if predictions is not None:
            values["class_accuracy"] = (
                (predictions[selected] == label).float().mean().item()
            )
        if count >= 2:
            values.update(
                distribution_scores(real[selected], fake[selected], seed=seed)
            )
        if count > 3:
            precision, recall = feature_precision_recall(
                real[selected].float().to(device), fake[selected].float().to(device)
            )
            values.update(feature_precision=precision, feature_recall=recall)
        results[str(label)] = values
    (output_dir / "per_class_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


class CleanFeatures:
    def __init__(self, device):
        from cleanfid.features import build_feature_extractor
        from cleanfid.resize import build_resizer

        self.device = device
        self.model = build_feature_extractor(
            "clean", device=device, use_dataparallel=False
        )
        self.resize = build_resizer("clean")

    @torch.no_grad()
    def __call__(self, images):
        from cleanfid.fid import get_batch_features

        rgb = (
            images.detach()
            .float()
            .clamp(-1, 1)
            .add(1)
            .mul(127.5)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        resized = torch.stack(
            [torch.from_numpy(self.resize(x).copy()).permute(2, 0, 1) for x in rgb]
        )
        return torch.from_numpy(
            get_batch_features(resized.float(), self.model, self.device)
        )


def frechet_distance(mean_a, covariance_a, mean_b, covariance_b):
    """Clean-FID's Gaussian distance using the current SciPy sqrtm API.

    clean-fid 0.1.35 calls the removed disp=False argument. Keep its feature
    protocol and numerical convention without patching SciPy or site-packages.
    """
    from scipy.linalg import sqrtm

    product_root = sqrtm(covariance_a @ covariance_b)
    if not np.isfinite(product_root).all():
        offset = 1e-6 * np.eye(len(mean_a))
        product_root = sqrtm((covariance_a + offset) @ (covariance_b + offset))
    if np.iscomplexobj(product_root):
        if not np.allclose(np.imag(np.diagonal(product_root)), 0, atol=1e-3):
            raise ValueError(
                "FID covariance square root has a significant imaginary trace."
            )
        product_root = np.real(product_root)
    difference = mean_a - mean_b
    return float(
        difference @ difference
        + np.trace(covariance_a)
        + np.trace(covariance_b)
        - 2 * np.trace(product_root)
    )


def distribution_scores(real, fake, *, full=False, seed=123, device="cpu"):
    from cleanfid.fid import kernel_distance

    real, fake = real.double().numpy(), fake.double().numpy()
    old_rng = np.random.get_state()
    np.random.seed(seed)
    try:
        scores = {
            "kid": float(
                kernel_distance(
                    real,
                    fake,
                    num_subsets=50,
                    max_subset_size=min(1000, len(real), len(fake)),
                )
            )
        }
    finally:
        np.random.set_state(old_rng)
    if full:
        scores["fid"] = float(
            frechet_distance(
                real.mean(0),
                np.cov(real, rowvar=False),
                fake.mean(0),
                np.cov(fake, rowvar=False),
            )
        )
        precision, recall = feature_precision_recall(
            torch.from_numpy(real).float().to(device),
            torch.from_numpy(fake).float().to(device),
        )
        scores.update(feature_precision=precision, feature_recall=recall)
    return scores


@torch.no_grad()
def evaluate_generation(
    model,
    loader,
    sample,
    output_dir,
    class_evaluator=None,
    *,
    seed=123,
    num_preview=64,
    progress=None,
    metadata=None,
    counted_models=None,
    conditional=None,
):
    """Evaluate the full loader; num_preview=0 disables the default sample grid."""
    output_dir = prepare_evaluation_dir(output_dir)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    features = CleanFeatures(device)
    real, fake, pictures = [], [], []
    correct, total = 0, 0
    conditional = class_evaluator is not None if conditional is None else conditional
    requested_labels, predicted_labels = [], []
    cost = SamplingCost(counted_models or {"generator": model}, device)
    context = (
        nullcontext(progress)
        if progress is not None
        else tqdm(
            total=len(loader) + 1,
            desc="Generation evaluation",
            unit="batch",
            dynamic_ncols=True,
        )
    )
    with context as bar, cost:
        for batch_index, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            torch.manual_seed(seed + batch_index)
            generated = cost.sample(sample, len(images), labels).clamp(-1, 1)
            real.append(features(images))
            fake.append(features(generated))
            requested_labels.append(labels.cpu())
            if total < num_preview:
                pictures.append(generated[: num_preview - total].cpu())
            if class_evaluator is not None:
                predicted = class_evaluator(generated).argmax(-1)
                predicted_labels.append(predicted.cpu())
                correct += (predicted == labels).sum().item()
            total += len(images)
            if class_evaluator is not None:
                bar.set_postfix(class_accuracy=f"{correct / total:.4f}", refresh=False)
            bar.update(1)
        real_features, fake_features = torch.cat(real), torch.cat(fake)
        metrics = distribution_scores(
            real_features, fake_features, full=True, seed=seed, device=device
        )
        metrics["examples"] = total
        if class_evaluator is not None:
            metrics["class_accuracy"] = correct / total
        if conditional:
            _save_class_metrics(
                output_dir,
                real_features,
                fake_features,
                torch.cat(requested_labels),
                torch.cat(predicted_labels) if predicted_labels else None,
                seed=seed,
                device=device,
            )
        _save_protocol(
            output_dir,
            metadata,
            cost,
            examples=total,
            seed=seed,
            conditional=conditional,
        )
        metrics.update(
            {f"{name}_nfe": count / total for name, count in cost.counts.items()}
        )
        if pictures:
            save_image(
                torch.cat(pictures).float(),
                output_dir / "samples.png",
                normalize=True,
                value_range=(-1, 1),
            )
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        save_metric_summary(
            metrics, output_dir, limits=evaluation_metric_limits(metrics)
        )
        bar.update(1)
        return metrics


@torch.no_grad()
def evaluate_super_resolution(
    model,
    loader,
    sample,
    output_dir,
    *,
    low_sampler=None,
    class_evaluator=None,
    seed=123,
    num_preview=16,
    metadata=None,
    counted_models=None,
    conditional=None,
    condition_transform=None,
    paired=True,
):
    from dl_utils.diffusion.kl_autoencoder import PerceptualLoss

    output_dir = prepare_evaluation_dir(output_dir)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    features = CleanFeatures(device)
    paired = paired and low_sampler is None
    perceptual = PerceptualLoss().to(device) if paired else None
    real, fake = [], []
    totals = {"observation_l1": 0.0, "psnr": 0.0, "bicubic_psnr": 0.0, "lpips": 0.0}
    correct = upstream_correct = preserved = count = 0
    requested_labels, predicted_labels = [], []
    conditional = class_evaluator is not None if conditional is None else conditional
    cost = SamplingCost(counted_models or {"generator": model}, device)
    with (
        cost,
        tqdm(
            total=len(loader) + 1,
            desc="Super-resolution evaluation",
            unit="batch",
            dynamic_ncols=True,
        ) as progress,
    ):
        for batch_index, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            # Timing covers both cascade stages, with the actual observation
            # retained for consistency metrics and previews.
            low = None

            def generate(images, labels):
                nonlocal low
                low = (
                    low_resolution(images)
                    if low_sampler is None
                    else low_sampler(len(images), labels)
                )
                if condition_transform is not None:
                    low = condition_transform(low, labels)
                return sample(low, labels)

            torch.manual_seed(seed + batch_index)
            generated = cost.sample(generate, images, labels).clamp(-1, 1)
            assert low is not None
            bicubic = upsample(low, images.shape[-2:]).clamp(-1, 1)
            real.append(features(images))
            fake.append(features(generated))
            requested_labels.append(labels.cpu())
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
                predicted_labels.append(predicted.cpu())
            if count == 0 and num_preview > 0:
                panels = (
                    (bicubic, generated, images) if paired else (bicubic, generated)
                )
                save_image(
                    torch.stack([panel[:num_preview] for panel in panels], 1)
                    .flatten(0, 1)
                    .float()
                    .cpu(),
                    output_dir / "samples.png",
                    nrow=len(panels),
                    normalize=True,
                    value_range=(-1, 1),
                )
            count += len(images)
            progress.set_postfix(
                observation_l1=f"{totals['observation_l1'] / count:.4f}", refresh=False
            )
            progress.update(1)
        real_features, fake_features = torch.cat(real), torch.cat(fake)
        metrics = {
            **distribution_scores(
                real_features, fake_features, full=True, seed=seed, device=device
            ),
            "examples": count,
            "observation_l1": totals["observation_l1"] / count,
            "condition_source": "real_downsample"
            if low_sampler is None
            else "generated",
        }
        if paired:
            metrics.update(
                {
                    name: totals[name] / count
                    for name in ("psnr", "bicubic_psnr", "lpips")
                }
            )
        if class_evaluator is not None:
            metrics.update(
                class_accuracy=correct / count,
                low_class_accuracy=upstream_correct / count,
                class_preservation_from_low=preserved / count,
            )
        if conditional:
            _save_class_metrics(
                output_dir,
                real_features,
                fake_features,
                torch.cat(requested_labels),
                torch.cat(predicted_labels) if predicted_labels else None,
                seed=seed,
                device=device,
            )
        _save_protocol(
            output_dir,
            {**(metadata or {}), "paired_metrics": paired},
            cost,
            examples=count,
            seed=seed,
            conditional=conditional,
        )
        metrics.update(
            {f"{name}_nfe": total / count for name, total in cost.counts.items()}
        )
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        save_metric_summary(
            metrics, output_dir, limits=evaluation_metric_limits(metrics)
        )
        progress.update(1)
        return metrics
