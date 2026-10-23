"""Quiet, sample-weighted training histories and held-out metric panels."""

import math

import torch

from dl_utils.plot._backend import pyplot as plt
from dl_utils.plot.curves import save_loss_panels
from dl_utils.training.metrics import save_metrics_csv


class TrainingMetrics:
    """Record batch means and optional time bins without owning the training loop."""

    def __init__(self, output_dir, panels):
        self.output_dir = output_dir
        self.panels = panels
        self.names = tuple(
            dict.fromkeys(name for names in panels.values() for name in names)
        )
        self.history = {"epoch": [], **{name: [] for name in self.names}}
        self.reset()

    def reset(self):
        self.sums = dict.fromkeys(self.names, 0.0)
        self.counts = dict.fromkeys(self.names, 0)

    def update(self, examples, **values):
        for name, value in values.items():
            value = (
                value.detach().mean().item() if torch.is_tensor(value) else float(value)
            )
            self.sums[name] += value * examples
            self.counts[name] += examples

    def update_bins(self, values, position, prefix):
        """Mean per-image errors in thirds of normalized time, with true counts."""
        bins = (position.detach() * 3).long().clamp(0, 2)
        sums = torch.zeros(3, device=values.device).scatter_add_(
            0, bins, values.detach().float()
        )
        counts = torch.bincount(bins, minlength=3)
        for band, total, count in zip(
            ("early", "middle", "late"), sums.tolist(), counts.tolist(), strict=True
        ):
            name = f"{prefix}_{band}"
            self.sums[name] += total
            self.counts[name] += count

    def mean(self, name):
        return (
            self.sums[name] / self.counts[name] if self.counts[name] else float("nan")
        )

    def postfix(self, *names):
        if len(names) > 2:
            raise ValueError("Show at most two live metrics.")
        return {name: f"{self.mean(name):.4f}" for name in names}

    def save(self, epoch):
        self.history["epoch"].append(epoch)
        for name in self.names:
            self.history[name].append(self.mean(name))
            self.history.setdefault(f"{name}_examples", []).append(self.counts[name])
        save_metrics_csv(self.history, self.output_dir / "metrics.csv")
        save_loss_panels(
            self.history["epoch"],
            {
                title: {name: self.history[name] for name in names}
                for title, names in self.panels.items()
            },
            self.output_dir / "metrics.png",
            ylabel="Value",
            marker="o",
        )


def save_metric_comparison(records, path):
    """One independent axis per metric; no shared scale for unlike units."""
    names = list(
        dict.fromkeys(
            name
            for record in records.values()
            for name, value in record.items()
            if name != "examples" and isinstance(value, (int, float))
        )
    )
    columns = min(3, len(names))
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(5 * columns, 3.5 * rows), squeeze=False
    )
    labels = list(records)
    for axis, name in zip(axes.flat, names):
        values = [records[label].get(name, float("nan")) for label in labels]
        axis.bar(labels, values, color="tab:blue")
        for index, value in enumerate(values):
            if math.isfinite(value):
                axis.annotate(
                    f"{value:.4g}",
                    (index, value),
                    xytext=(0, 5 if value >= 0 else -5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                )
        axis.set_title(name.replace("_", " "))
        axis.margins(y=0.2)
        if "accuracy" in name or name in (
            "feature_precision",
            "feature_recall",
            "class_preservation_from_low",
        ):
            axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.3)
    for axis in list(axes.flat)[len(names) :]:
        axis.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_metric_summary(metrics, output_dir):
    save_metric_comparison({"Evaluation": metrics}, output_dir / "metrics.png")


def save_classifier_panels(results, output_dir):
    """Noise-level loss/accuracy curves and per-level confusion counts."""
    times = list(map(float, results))
    save_loss_panels(
        times,
        {
            "Cross entropy": {
                "cross_entropy": [r["cross_entropy"] for r in results.values()]
            },
            "Accuracy": {
                name: [r[name] for r in results.values()]
                for name in ("accuracy", "macro_accuracy")
            },
        },
        output_dir / "metrics.png",
        xlabel="Noise time",
        ylabel="Value",
        marker="o",
    )
    fig, axes = plt.subplots(
        1, len(results), figsize=(4 * len(results), 4), squeeze=False
    )
    for axis, (time, record) in zip(axes.flat, results.items(), strict=True):
        counts = record["confusion"]
        threshold = max(max(row) for row in counts) / 2
        axis.imshow(counts, cmap="Blues")
        for row, values in enumerate(counts):
            for column, count in enumerate(values):
                axis.text(
                    column,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    color="white" if count > threshold else "black",
                )
        axis.set(
            title=f"Noise time {time}",
            xlabel="Predicted class",
            ylabel="True class",
            xticks=range(len(counts)),
            yticks=range(len(counts)),
        )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion.png", dpi=160)
    plt.close(fig)
