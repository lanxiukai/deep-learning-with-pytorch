"""Shared RGB features, distribution metrics and image generation evaluation."""

import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.evaluation.distribution_metrics import feature_precision_recall
from dl_utils.filesystem.directories import reset_dir
from dl_utils.plot.curves import save_metric_summary
from dl_utils.plot.images import save_image_row_grid


def prepare_evaluation_dir(output_dir):
    """Keep the requested directory as the latest report and archive completed runs."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True)
        return output_dir
    working = Path.cwd().resolve()
    completed = any(
        (output_dir / name).exists()
        for name in ("metrics.json", "metrics.png", "protocol.json")
    )
    if (
        completed
        and not output_dir.is_symlink()
        and output_dir.resolve() not in (working, *working.parents)
    ):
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
    difference = mean_a - mean_b
    return float(
        difference @ difference
        + np.trace(covariance_a)
        + np.trace(covariance_b)
        - 2 * np.trace(product_root).real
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
    per_class_metrics=True,
):
    """Evaluate the full loader; num_preview=0 disables the default sample grid."""
    output_dir = prepare_evaluation_dir(output_dir)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    features = CleanFeatures(device)
    real, fake, pictures = [], [], []
    correct, total = 0, 0
    conditional = class_evaluator is not None if conditional is None else conditional
    by_class = conditional and per_class_metrics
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
            if by_class:
                requested_labels.append(labels.cpu())
            if total < num_preview:
                pictures.append(generated[: num_preview - total].cpu())
            if class_evaluator is not None:
                predicted = class_evaluator(generated).argmax(-1)
                if by_class:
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
        if by_class:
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
def evaluate_latent_samples(
    model,
    codec,
    state,
    output_dir,
    sampler,
    *,
    full_evaluation=False,
    data_root=None,
    description=None,
    title=None,
    samples_per_class=8,
    seed=123,
    **sampling,
):
    """Decode a fixed noise grid for each class, optionally score the validation split."""
    device = next(model.parameters()).device
    classes = state["data_config"]["classes"]
    latent_shape = (model.in_channels, model.sample_size, model.sample_size)
    torch.manual_seed(seed)
    noise = torch.randn(samples_per_class, *latent_shape, device=device)

    def decode(noise, labels):
        latents = sampler(model, noise, labels=labels, **sampling)
        return codec.decode_latent(latents, latent_scale=state["latent_scale"])

    loader = None
    if full_evaluation:
        loader = make_loader(
            root=evaluation_data_root(state, data_root), split="validation"
        )

    # One step per class and one for the grid. Validation adds batches and scoring.
    total = len(classes) + 1
    if loader is not None:
        total += len(loader) + 1
    name = description or title or "Generation"
    with tqdm(total=total, desc=name, unit="step", dynamic_ncols=True) as progress:
        rows = []
        for index, class_name in enumerate(classes):
            progress.set_description(f"{name} | {class_name}")
            labels = torch.full((samples_per_class,), index, device=device)
            # Match the random increments as well as the starting noise across rows.
            torch.manual_seed(seed + 1)
            rows.append(decode(noise, labels).cpu())
            progress.update(1)

        progress.set_description(f"{name} | Saving grid")
        output_dir.mkdir(parents=True, exist_ok=True)
        save_image_row_grid(
            rows, classes, output_dir / "samples.png", title=title, dpi=120
        )
        progress.update(1)
        if loader is None:
            return

        progress.set_description(f"{name} | Validation")

        def sample(count, labels):
            return decode(torch.randn(count, *latent_shape, device=device), labels)

        method = sampling.get("solver") or getattr(
            sampler, "__name__", "custom"
        ).removeprefix("sample_")
        evaluate_generation(
            model,
            loader,
            sample,
            output_dir / "evaluation_validation",
            seed=seed,
            num_preview=0,
            progress=progress,
            conditional=True,
            per_class_metrics=False,
            metadata={"sampler": {"method": method, **sampling}},
        )
