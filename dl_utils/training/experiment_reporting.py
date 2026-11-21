"""Record caller-owned experiments without choosing algorithms or budgets."""

import csv
import json
import platform
import shutil
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dl_utils.filesystem.directories import reset_dir


def _json_value(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, default=_json_value, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def create_run(
    output_root: Path,
    config: dict,
    *,
    sources: Sequence[Path],
    project_root: Path,
    inputs: Iterable[str | Path] = (),
) -> Path:
    """Refresh the result directory unless it contains an input needed by this run."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    project_root = project_root.resolve()
    destination_root = output_root.resolve()
    if project_root.is_relative_to(destination_root):
        raise ValueError("The experiment output must not contain the project root.")

    relatives = [
        (project_root / source).resolve(strict=True).relative_to(project_root)
        for source in sources
    ]
    input_paths = [
        (Path(path).absolute(), Path(path).resolve(strict=True)) for path in inputs
    ]
    if any(
        original.is_relative_to(output_root.absolute())
        or resolved.is_relative_to(destination_root)
        for original, resolved in input_paths
    ):
        output_root.mkdir(parents=True, exist_ok=True)
    else:
        reset_dir(output_root)

    source_names = []
    for relative in relatives:
        destination = output_root / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project_root / relative, destination)
        source_names.append(relative.as_posix())
    write_json(output_root / "config.json", config)
    write_json(
        output_root / "runtime.json",
        {
            "created_utc": timestamp,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": version("matplotlib"),
            "system": platform.system(),
            "machine": platform.machine(),
            "sources": source_names,
        },
    )
    return output_root


def save_report(
    output_dir: Path,
    curves: Mapping[str, NDArray],
    *,
    steps: NDArray,
    xlabel: str,
    ylabel: str,
    title: str,
    metadata: dict | None = None,
    name: str = "metrics",
) -> dict:
    """Save raw runs, pointwise dispersion, final scores and a standalone plot.

    Each series is [independent run, step]. Series may have different run counts;
    a single deterministic reference has zero dispersion. Bands are descriptive
    q10/q90 across runs, not confidence intervals. No smoothing is applied.
    """
    if not name or Path(name).name != name:
        raise ValueError("name must be a nonempty filename component.")
    steps = np.asarray(steps)
    if steps.ndim != 1 or steps.size == 0 or not np.isfinite(steps).all():
        raise ValueError("steps must be a nonempty finite vector.")
    if not curves:
        raise ValueError("curves must contain at least one series.")
    raw, statistics, summary = {}, {}, {}
    for label, values in curves.items():
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(steps):
            raise ValueError("Each series must have shape (runs, len(steps)).")
        if not np.isfinite(values).all():
            raise ValueError("Report series must be finite.")
        raw[label] = values
        statistics[label] = {
            "mean": values.mean(axis=0),
            "std": values.std(axis=0, ddof=1)
            if len(values) > 1
            else np.zeros(len(steps)),
            "q10": np.quantile(values, 0.1, axis=0),
            "q90": np.quantile(values, 0.9, axis=0),
        }
        summary[label] = {
            "num_runs": len(values),
            "finals": values[:, -1].tolist(),
            **{stat: float(array[-1]) for stat, array in statistics[label].items()},
        }
    np.savez_compressed(output_dir / f"{name}_raw.npz", steps=steps, **raw)
    with (output_dir / f"{name}_curves.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "step", "mean", "std", "q10", "q90"])
        for label, stats in statistics.items():
            for index, step in enumerate(steps):
                writer.writerow(
                    [
                        label,
                        step,
                        *(stats[stat][index] for stat in ("mean", "std", "q10", "q90")),
                    ]
                )
    with (output_dir / f"{name}_finals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "run_index", "final_value"])
        for label, values in raw.items():
            writer.writerows(
                (label, run, value) for run, value in enumerate(values[:, -1])
            )
    report = {
        "title": title,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "dispersion": "sample standard deviation; q10/q90 descriptive run quantiles; one-run std=0",
        "series": summary,
        "metadata": metadata or {},
    }
    write_json(output_dir / f"{name}_summary.json", report)
    from dl_utils.plot._backend import pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5))
    for label, stats in statistics.items():
        if len(steps) == 1:
            (line,) = axis.plot(
                steps, stats["mean"], marker="o", linestyle="none", label=label
            )
            # Quantiles need not surround the mean for skewed run distributions.
            axis.vlines(
                steps, stats["q10"], stats["q90"], color=line.get_color(), linewidth=2
            )
        else:
            (line,) = axis.plot(steps, stats["mean"], label=label)
            axis.fill_between(
                steps, stats["q10"], stats["q90"], color=line.get_color(), alpha=0.16
            )
    if len(steps) == 1:
        axis.set_xticks(steps)
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.text(
        0.5,
        0.02,
        "Markers: run means. Segments: descriptive 10–90% run quantiles. Single reference: no dispersion."
        if len(steps) == 1
        else "Lines: run means. Shading: descriptive 10–90% run quantiles. Single reference: no dispersion.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(output_dir / f"{name}.png", dpi=160)
    plt.close(figure)
    return report
