"""Compare Euler PF-ODE, Heun PF-ODE and reverse VP-SDE generation.

Run 3.0_vp_sde.py first. For positive GUIDANCE, also train
4.0_noisy_classifier.py for CLASSIFIER_CHECKPOINT and the independent clean
CLASS_EVALUATOR through classifiers.train_evaluator() with caller-owned settings.

All solvers reuse the same initial noise stream and integration time grid.
The interval count is matched; Heun uses two score predictions per interval,
while Euler and reverse SDE use one. ESTIMATE_CLEAN adds one final prediction.

By default, each solver saves an 8x8 samples.png, a 4x8 reverse_diffusion.png,
metrics.{json,png} and protocol.json. Trajectories reuse accepted sampling states;
the final clean estimate is labelled separately from the positive-time cutoff.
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
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.diffusion.vp_sde import VPSDE
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_metric_comparison
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/vp-sde/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
SOLVERS = ("euler", "heun", "reverse_sde")
STEPS = 50
ESTIMATE_CLEAN = True  # Apply a final clean-image estimate at the cutoff time.
# Capture the first samples across batches; 0 disables trajectory plots.
NUM_TRAJECTORY = 4
TRAJECTORY_FRAMES = 8
CLASSIFIER_CHECKPOINT = (
    infer_project_root() / "output/diffusion/classifiers/noisy/ema.pth"
)
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
GUIDANCE = 0.0  # Positive values use both independently trained classifiers.


def _trajectory_indices():
    """Select accepted grid states, reserving the last column for clean estimation."""
    if NUM_TRAJECTORY == 0:
        return set()
    if NUM_TRAJECTORY < 0 or TRAJECTORY_FRAMES < 2:
        raise ValueError(
            "Trajectories need a positive sample count and at least two frames."
        )
    grid_frames = TRAJECTORY_FRAMES - int(ESTIMATE_CLEAN)
    indices = (
        torch.linspace(0, STEPS, min(grid_frames, STEPS + 1)).round().long().tolist()
    )
    if ESTIMATE_CLEAN:
        indices.append(STEPS + 1)
    return set(indices)


def _save_reverse_diffusion(image_rows, times, solver, output_path):
    """Plot actual descending-time states and the optional final clean estimate."""
    save_image_row_grid(
        image_rows,
        [f"Sample {index + 1}" for index in range(len(image_rows))],
        output_path,
        title=f"VP {solver}: {STEPS} intervals, final clean estimate={ESTIMATE_CLEAN}",
        column_labels=[
            "Clean estimate" if time == 0 else f"t={time:.4g}" for time in times
        ],
        dpi=120,
    )


def _evaluate_solver(
    model, state, loader, solver, output_dir, *, classifier, evaluator, progress
):
    """Evaluate one solver using its own copy of the common initial noise stream."""
    device = next(model.parameters()).device
    sde = VPSDE(**state["algorithm"]["sde"])
    # SDE step seeds are SEED .. SEED + len(loader) - 1; keep this stream separate.
    initial_noise_seed = SEED + len(loader)
    noise_generator = torch.Generator(device=device).manual_seed(initial_noise_seed)
    selected_indices = _trajectory_indices()
    trajectory_batches, trajectory_times = [], []
    captured = 0

    def sample(count, labels):
        """Generate a batch and capture the remaining requested trajectories."""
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
            """Keep selected accepted states without extra score predictions."""
            nonlocal frame_index
            if frame_index in selected_indices:
                frames.append(images[:capture_count].detach().cpu().clone())
                frame_times.append(time)
            frame_index += 1

        generated = sde.sample(
            model,
            noise,
            steps=STEPS,
            solver=solver,
            estimate_clean=ESTIMATE_CLEAN,
            classifier=classifier,
            labels=labels,
            guidance=GUIDANCE,
            time_min=state["algorithm"]["time_min"],
            time_embedding_scale=state["algorithm"]["time_embedding_scale"],
            on_step=record_step if capture_count > 0 else None,
        )
        if frames:
            trajectory_batches.append(torch.stack(frames, dim=1))
            if not trajectory_times:
                trajectory_times.extend(frame_times)
            captured += capture_count
        return generated

    counted_models = {"score_model": model}
    if classifier is not None:
        counted_models["guidance_classifier"] = classifier
    metrics = evaluate_generation(
        model,
        loader,
        sample,
        output_dir,
        evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
        progress=progress,
        metadata={
            "algorithm": "vp_sde_solver_comparison",
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "training_algorithm": state["algorithm"],
            "split": SPLIT,
            "sampler": {
                "solver": solver,
                "steps": STEPS,
                "estimate_clean": ESTIMATE_CLEAN,
                "guidance": GUIDANCE,
            },
            "comparison": {
                "initial_noise_seed": initial_noise_seed,
                "initial_noise_policy": "independent generator reset to the same seed for each solver",
                "budget": "same integration intervals; Heun uses twice the score calls per interval",
                "trajectory_samples": NUM_TRAJECTORY,
                "trajectory_frames": len(selected_indices),
                "trajectory_timing": "state capture included in the first observed sampling batches",
            },
        },
        counted_models=counted_models,
        conditional=bool(GUIDANCE),
    )
    if trajectory_batches:
        _save_reverse_diffusion(
            torch.cat(trajectory_batches),
            trajectory_times,
            solver,
            output_dir / "reverse_diffusion.png",
        )
    cost = json.loads((output_dir / "protocol.json").read_text())["sampling"]
    return {**metrics, "seconds_per_image": cost["seconds_per_image"]}


def main():
    if (
        not SOLVERS
        or len(set(SOLVERS)) != len(SOLVERS)
        or any(solver not in ("euler", "heun", "reverse_sde") for solver in SOLVERS)
    ):
        raise ValueError(
            "Choose distinct solvers from 'euler', 'heun' and 'reverse_sde'."
        )
    if not isinstance(STEPS, int) or STEPS < 1:
        raise ValueError("STEPS must be a positive integer.")
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    classifier = evaluator = None
    if GUIDANCE:
        classifier, _ = load_model(CLASSIFIER_CHECKPOINT, device)
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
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
        desc="VP-SDE solver comparison",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        records = {}
        for solver in SOLVERS:
            progress.set_description(f"VP-SDE: {solver}", refresh=False)
            records[solver] = _evaluate_solver(
                model,
                state,
                loader,
                solver,
                output_dir / solver,
                classifier=classifier,
                evaluator=evaluator,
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
