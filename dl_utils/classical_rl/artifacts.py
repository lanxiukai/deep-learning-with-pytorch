"""Explicit-path records and plots from prepared learning trajectories.

Experiment configuration, interaction loops, output locations, and artifact
ordering belong to the caller. Plotting is imported only when a figure is saved.
"""

import csv
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from dl_utils.classical_rl.bandits import IntArray


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def snapshot_sources(
    project_root: Path, output_dir: Path, source_files: Sequence[Path]
) -> list[str]:
    """Copy explicitly selected sources with their repository-relative layout."""
    snapshots = []
    for relative_path in source_files:
        destination = output_dir / "source" / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project_root / relative_path, destination)
        snapshots.append((Path("source") / relative_path).as_posix())
    return snapshots


def save_tables(
    output_dir: Path,
    curves: dict,
    final_rows: list[dict],
    *,
    metric_names: Sequence[str],
    statistic_names: Sequence[str],
) -> None:
    statistic_fields = [
        f"{metric}_{statistic}"
        for metric in metric_names
        for statistic in statistic_names
    ]
    with (output_dir / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["algorithm", "step", *statistic_fields]
        )
        writer.writeheader()
        for algorithm, metrics in curves.items():
            num_steps = len(metrics[metric_names[0]]["mean"])
            for index in range(num_steps):
                row = {"algorithm": algorithm, "step": index + 1}
                row.update(
                    {
                        f"{metric}_{statistic}": float(
                            metrics[metric][statistic][index]
                        )
                        for metric in metric_names
                        for statistic in statistic_names
                    }
                )
                writer.writerow(row)
    with (output_dir / "final_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["algorithm", "run_index", *metric_names]
        )
        writer.writeheader()
        writer.writerows(final_rows)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["algorithm", *statistic_fields])
        writer.writeheader()
        for algorithm, metrics in curves.items():
            row = {"algorithm": algorithm}
            row.update(
                {
                    f"{metric}_{statistic}": float(metrics[metric][statistic][-1])
                    for metric in metric_names
                    for statistic in statistic_names
                }
            )
            writer.writerow(row)


def save_summary_plot(
    path: Path,
    curves: dict,
    *,
    steps: IntArray,
    metric_labels: Mapping[str, str],
    algorithm_labels: Mapping[str, str],
    title: str,
    caption: str,
    metric_limits: Mapping[str, tuple[float, float]],
    x_label: str = "Observed pulls per learning run",
) -> None:
    """Plot caller-prepared means and q10/q90 bands with explicit labels."""
    from dl_utils.plot._backend import pyplot as plt

    figure, axes = plt.subplots(1, len(metric_labels), figsize=(16, 5.5), squeeze=False)
    colors = (
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
        "tab:brown",
    )
    styles = ("-", "--", "-.", ":")
    for axis, (metric, label) in zip(axes[0], metric_labels.items()):
        for index, (algorithm, metrics) in enumerate(curves.items()):
            color, style = colors[index % len(colors)], styles[index % len(styles)]
            statistics = metrics[metric]
            axis.plot(
                steps,
                statistics["mean"],
                label=algorithm_labels[algorithm],
                color=color,
                linestyle=style,
                linewidth=1.8,
            )
            axis.fill_between(
                steps, statistics["q10"], statistics["q90"], color=color, alpha=0.13
            )
        axis.set_xlabel(x_label)
        axis.set_ylabel(label)
        axis.set_xlim(0, steps[-1])
        axis.set_ylim(bottom=0)
        if metric in metric_limits:
            axis.set_ylim(*metric_limits[metric])
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=9)
    figure.suptitle(title, fontsize=12)
    figure.text(0.5, 0.03, caption, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.12, 1, 0.88))
    figure.savefig(path, dpi=200)
    plt.close(figure)
