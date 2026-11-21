"""Static curve and panel rendering from prepared numeric series."""

import csv
import math
import os
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path

from dl_utils.plot._backend import pyplot as _plt


def save_curve(
    steps: Sequence[float],
    curves: Mapping[str, Sequence[float]],
    path: str | PathLike[str],
    *,
    xlabel: str = "Step",
    ylabel: str = "Value",
    title: str | None = None,
    csv_path: str | PathLike[str] | None = None,
) -> None:
    """
    Plot one or more curves and optionally save the raw values to CSV.

    Args:
        steps: x-axis values (e.g., steps or epochs).
        curves: mapping from curve name to y values.
        path: output image path.
        xlabel, ylabel, title: labeling for the figure.
        csv_path: optional path to save the underlying data.
    """
    if not curves:
        raise ValueError("save_curve: curves is empty.")

    x_list = list(steps)
    step_count = len(x_list)

    # Normalize inputs to lists of floats and validate lengths
    norm_curves: dict[str, list[float]] = {}
    for name, curve_values in curves.items():
        y_list = list(map(float, curve_values))
        if len(y_list) != step_count:
            raise ValueError(
                f"save_curve: length mismatch for '{name}', expected {step_count} got {len(y_list)}."
            )
        norm_curves[name] = y_list

    path_str = os.fspath(path)
    os.makedirs(os.path.dirname(path_str), exist_ok=True)
    _plt.figure(figsize=(8, 5))
    for name, curve_values in norm_curves.items():
        _plt.plot(x_list, curve_values, label=name)
    _plt.xlabel(xlabel)
    _plt.ylabel(ylabel)
    if title:
        _plt.title(title)
    if len(norm_curves) > 1:
        _plt.legend()
    _plt.grid(True, alpha=0.3)
    _plt.tight_layout()
    _plt.savefig(path_str, dpi=200)
    _plt.close()

    if csv_path:
        csv_path_str = os.fspath(csv_path)
        os.makedirs(os.path.dirname(csv_path_str), exist_ok=True)
        header = [xlabel] + list(norm_curves.keys())
        rows = zip(x_list, *norm_curves.values())
        with open(csv_path_str, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)


def save_bandit_curves(
    output, algorithm, title, curves, *, num_steps, num_arms, num_runs
):
    """Save reward and optimal-action curves for one bandit method."""
    output.mkdir(parents=True, exist_ok=True)
    steps = range(1, num_steps + 1)
    metrics = (
        ("average_reward", "Average reward", (0, 1)),
        ("optimal_action_percent", "Optimal action (%)", (0, 100)),
    )
    for index, (filename, ylabel, limits) in enumerate(metrics):
        figure, axis = _plt.subplots(figsize=(8, 4.5))
        for label, values in curves.items():
            axis.plot(steps, values[index], label=label, linewidth=1)
        axis.set(
            xlabel="Step",
            ylabel=ylabel,
            xlim=(1, max(2, num_steps)),
            ylim=limits,
            title=f"{title} | {num_arms} arms | {num_runs} independent runs",
        )
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / f"{algorithm}_{filename}.png", dpi=150)
        _plt.close(figure)


def save_convergence_comparison(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    path: str | PathLike[str],
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    minimum_early_span: float = 1.0,
) -> None:
    """Show curves with individual x coordinates in full and early linear views."""
    figure, (overview, early) = _plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis in (overview, early):
        for label, (steps, values) in curves.items():
            axis.plot(steps, values, marker=".", markersize=3, label=label)
        axis.set(xlabel=xlabel, xscale="linear", xlim=(0, None))
        axis.grid(alpha=0.25)
    endpoints = sorted({float(steps[-1]) for steps, _ in curves.values()})
    early_limit = endpoints[-2] if len(endpoints) > 1 else endpoints[-1] / 2
    early.set(
        title="Early backups",
        xlim=(0, max(1.05 * early_limit, minimum_early_span)),
    )
    overview.set(title="All backups", ylabel=ylabel)
    overview.legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    _plt.close(figure)


def save_loss_panels(
    steps: Sequence[float],
    panels: Mapping[str, Mapping[str, Sequence[float]]],
    path: str | PathLike[str],
    *,
    xlabel: str = "epoch",
    ylabel: str = "loss",
    marker: str | None = None,
) -> None:
    """Save related loss groups on vertically stacked independent-y panels.

    ``panels`` maps each subplot title to one or more labelled curves. Every
    curve must have the same number of values as ``steps``.
    """
    x_values = list(map(float, steps))
    if not x_values:
        raise ValueError("save_loss_panels: steps is empty.")
    if not panels:
        raise ValueError("save_loss_panels: panels are empty.")

    normalized_panels = {}
    for title, curves in panels.items():
        if not curves:
            raise ValueError(f"save_loss_panels: panel '{title}' has no curves.")
        normalized_curves = {}
        for label, values in curves.items():
            normalized_values = list(map(float, values))
            if len(normalized_values) != len(x_values):
                raise ValueError(
                    f"save_loss_panels: curve '{label}' in panel "
                    f"'{title}' does not match steps."
                )
            normalized_curves[label] = normalized_values
        normalized_panels[title] = normalized_curves

    path_str = os.fspath(path)
    parent = os.path.dirname(path_str)
    if parent:
        os.makedirs(parent, exist_ok=True)

    num_panels = len(normalized_panels)
    fig, axes = _plt.subplots(
        num_panels,
        1,
        figsize=(7, 3 * num_panels),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    axes = axes[:, 0]
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    line_styles = ("-", "--", "-.", ":")

    for axis, (title, curves) in zip(axes, normalized_panels.items()):
        for index, (label, values) in enumerate(curves.items()):
            axis.plot(
                x_values,
                values,
                color=colors[index % len(colors)],
                linestyle=line_styles[index % len(line_styles)],
                marker=marker,
                label=label,
            )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.legend()
        axis.grid(alpha=0.3)

    axes[-1].set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(path_str, dpi=300)
    _plt.close(fig)


def save_metric_comparison(records, path, *, limits=None):
    """Plot prepared numeric records, with one independent axis per metric.

    Optional limits maps metric names to (lower, upper) axis bounds. Metric
    selection and interpretation belong to the caller; no models are executed.
    """
    names = list(
        dict.fromkeys(
            name
            for record in records.values()
            for name, value in record.items()
            if name != "examples" and isinstance(value, (int, float))
        )
    )
    if not names:
        raise ValueError("No numeric metrics to plot.")
    limits = {} if limits is None else limits
    columns = min(3, len(names))
    rows = math.ceil(len(names) / columns)
    fig, axes = _plt.subplots(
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
        if name in limits:
            axis.set_ylim(*limits[name])
        axis.grid(axis="y", alpha=0.3)
    for axis in list(axes.flat)[len(names) :]:
        axis.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    _plt.close(fig)


def save_metric_summary(metrics, output_dir, *, limits=None):
    save_metric_comparison(
        {"Evaluation": metrics}, Path(output_dir) / "metrics.png", limits=limits
    )
