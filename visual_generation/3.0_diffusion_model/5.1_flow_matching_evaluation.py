"""Compare unconditional CFM generation with Euler and Heun integration.

Run 5.0_flow_matching.py first. Model geometry and the time embedding scale come
from its ema.pth.
Both solvers reuse the same initial noise stream and integration time grid.
The interval count is matched; Heun uses two velocity predictions per interval,
while Euler uses one.

By default, each solver saves an 8x8 samples.png, a 4x8 flow_trajectory.png,
metrics.{json,png} and protocol.json. Trajectories reuse accepted sampling states
from noise at t=0 to generated images at t=1, without extra model predictions.
Root metrics.{json,csv,png} compare FID, KID and feature precision/recall over the
entire selected split, together with network evaluations and sampling seconds per image.
"""

import csv
import json

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.evaluation import evaluate_generation, prepare_evaluation_dir
from dl_utils.diffusion.flow_matching import sample_velocity
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_metric_comparison
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/cfm/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
SOLVERS = ("euler", "heun")
STEPS = 50
# Capture the first samples across batches; 0 disables trajectory plots.
NUM_TRAJECTORY = 4
TRAJECTORY_FRAMES = 8


def _trajectory_indices():
    """Select accepted grid states, including noise at t=0 and output at t=1."""
    if NUM_TRAJECTORY == 0:
        return set()
    if NUM_TRAJECTORY < 0 or TRAJECTORY_FRAMES < 2:
        raise ValueError(
            "Trajectories need a positive sample count and at least two frames."
        )
    return set(
        torch.linspace(0, STEPS, min(TRAJECTORY_FRAMES, STEPS + 1))
        .round()
        .long()
        .tolist()
    )


def _save_flow_trajectory(image_rows, times, solver, output_path):
    """Plot accepted states with one sample per row and increasing t per column."""
    save_image_row_grid(
        image_rows,
        [f"Sample {index + 1}" for index in range(len(image_rows))],
        output_path,
        title=f"CFM {solver}: {STEPS} intervals, noise to data",
        column_labels=[
            "t=0 (noise)"
            if time == 0
            else "t=1 (generated)"
            if time == 1
            else f"t={time:.3g}"
            for time in times
        ],
        dpi=120,
    )


def _evaluate_solver(
    model, state, loader, solver, output_dir, *, trajectory_indices, progress
):
    """Evaluate one solver using its own copy of the common initial noise stream."""
    device = next(model.parameters()).device
    time_embedding_scale = state["algorithm"]["time_embedding_scale"]
    noise_generator = torch.Generator(device=device).manual_seed(SEED)
    trajectory_batches, trajectory_times = [], []
    captured = 0

    def sample(count, _labels):
        """Generate without class labels and capture the requested trajectories."""
        nonlocal captured
        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
            generator=noise_generator,
        )
        capture_count = min(NUM_TRAJECTORY - captured, count)
        frames, frame_times = [], []
        frame_index = 0

        def record_step(time, images):
            """Keep selected accepted states without extra velocity predictions."""
            nonlocal frame_index
            if frame_index in trajectory_indices:
                frames.append(images[:capture_count].detach().cpu().clone())
                frame_times.append(time)
            frame_index += 1

        generated = sample_velocity(
            model,
            noise,
            steps=STEPS,
            solver=solver,
            time_embedding_scale=time_embedding_scale,
            on_step=record_step if capture_count > 0 else None,
        )
        if frames:
            trajectory_batches.append(torch.stack(frames, dim=1))
            if not trajectory_times:
                trajectory_times.extend(frame_times)
            captured += capture_count
        return generated

    metrics = evaluate_generation(
        model,
        loader,
        sample,
        output_dir,
        seed=SEED,
        num_preview=NUM_PREVIEW,
        progress=progress,
        metadata={
            "algorithm": "unconditional_cfm_solver_comparison",
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "training_algorithm": state["algorithm"],
            "split": SPLIT,
            "sampler": {
                "solver": solver,
                "steps": STEPS,
                "time_start": 0.0,
                "time_end": 1.0,
                "time_embedding_scale": time_embedding_scale,
            },
            "comparison": {
                "initial_noise_seed": SEED,
                "initial_noise_policy": "independent generator reset to the same seed for each solver",
                "budget": "same integration intervals; Heun uses twice the velocity calls per interval",
                "trajectory_samples": NUM_TRAJECTORY,
                "trajectory_frames": len(trajectory_indices),
                "trajectory_timing": "state capture included in the first observed sampling batches",
            },
        },
        counted_models={"velocity_model": model},
        conditional=False,
    )
    if trajectory_batches:
        _save_flow_trajectory(
            torch.cat(trajectory_batches),
            trajectory_times,
            solver,
            output_dir / "flow_trajectory.png",
        )
    cost = json.loads((output_dir / "protocol.json").read_text())["sampling"]
    return {**metrics, "seconds_per_image": cost["seconds_per_image"]}


def main():
    if (
        not SOLVERS
        or len(set(SOLVERS)) != len(SOLVERS)
        or any(solver not in ("euler", "heun") for solver in SOLVERS)
    ):
        raise ValueError("Choose distinct solvers from 'euler' and 'heun'.")
    if not isinstance(STEPS, int) or isinstance(STEPS, bool) or STEPS < 1:
        raise ValueError("STEPS must be a positive integer.")
    trajectory_indices = _trajectory_indices()
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    if state["algorithm"]["task"] != "cfm" or model.num_classes is not None:
        raise ValueError(
            "Use the unconditional CFM EMA checkpoint from 5.0_flow_matching.py."
        )
    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
        image_size=model.sample_size,
        augment=False,
        shuffle=False,
    )
    output_dir = prepare_evaluation_dir(CHECKPOINT.parent / f"evaluation_{SPLIT}")
    with tqdm(
        total=len(SOLVERS) * (len(loader) + 1),
        desc="CFM solver comparison",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        records = {}
        for solver in SOLVERS:
            progress.set_description(f"CFM: {solver}", refresh=False)
            records[solver] = _evaluate_solver(
                model,
                state,
                loader,
                solver,
                output_dir / solver,
                trajectory_indices=trajectory_indices,
                progress=progress,
            )
    (output_dir / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")
    metric_names = list(
        dict.fromkeys(name for record in records.values() for name in record)
    )
    with (output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["solver", *metric_names])
        writer.writeheader()
        writer.writerows(
            {"solver": solver, **record} for solver, record in records.items()
        )
    save_metric_comparison(
        records,
        output_dir / "metrics.png",
        limits=evaluation_metric_limits(metric_names),
    )


if __name__ == "__main__":
    main()
