"""Evaluate class-guided VP generation using an independent class evaluator.

Run 3.0_vp_sde.py, 4.0_noisy_classifier.py and 4.1_class_evaluator.py first.
Keep their class mappings aligned. The score model and guidance classifier must
share a VP schedule, and the classifier must cover the model's sampling time range.

Each guidance_<strength>/ directory contains class_0/, class_1/ and class_2/.
With default previews, each class saves an 8x8 sample grid, a 4x8
reverse_diffusion.png, generation metrics and protocol. The solver is fixed;
all strengths and classes reuse the same initial noise for matching samples.
Models are loaded once, and conditions run sequentially. CG uses real labels only.

Class FID/KID use real images of the matching class.
Each strength's metrics.{json,csv,png} compare its classes; root metrics compare
all strength/class conditions, including generated-image class accuracy,
network evaluations and sampling seconds per image. Class accuracy uses the clean
evaluator from 4.1, independently of the guidance classifier. Real-image classifier
diagnostics are saved by 4.0 after training.
Generation reports are saved under vp-sde/evaluation_cg_<split>/.
"""

import csv
import json

import torch
from torch.utils.data import DataLoader, Subset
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

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/vp-sde"
CHECKPOINT = PROJECT_ROOT / "output/diffusion/classifiers/noisy/ema.pth"
SCORE_CHECKPOINT = OUTPUT_DIR / "ema.pth"
CLASS_EVALUATOR = PROJECT_ROOT / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
SPLIT = "validation"

# Fix the integration method and compare guidance strengths for every class.
SOLVER = "heun"  # "euler", "heun", or "reverse_sde"
STEPS = 50
ESTIMATE_CLEAN = True
GUIDANCE_VALUES = (5.0, 8.0)
NUM_PREVIEW = 64
# Capture the first samples across batches; 0 disables trajectory plots.
NUM_TRAJECTORY = 4
TRAJECTORY_FRAMES = 8


def _class_loaders(loader, class_names):
    """Reference each guided condition against its own real AFHQ class."""
    if loader.dataset.classes != class_names:
        raise ValueError(
            "Evaluation data and checkpoints must use the same class mapping."
        )
    references = []
    for label, name in enumerate(class_names):
        indices = [
            index
            for index, record in enumerate(loader.dataset.records)
            if record[1] == label
        ]
        if len(indices) < 2:
            raise ValueError(
                f"Class {label} ({name}) needs at least two reference images."
            )
        references.append(
            DataLoader(
                Subset(loader.dataset, indices),
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=loader.pin_memory,
            )
        )
    return references


def _trajectory_indices():
    """Reserve selected grid states and the optional final clean estimate."""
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


def _evaluate_condition(
    model,
    score_state,
    classifier,
    loader,
    label,
    name,
    output_dir,
    *,
    guidance,
    initial_noise_seed,
    dependencies,
    evaluator,
    progress,
):
    """Generate one fixed condition and score it against its matching reference."""
    device = next(model.parameters()).device
    sde = VPSDE(**score_state["algorithm"]["sde"])
    generator = torch.Generator(device=device).manual_seed(initial_noise_seed)
    selected_indices = _trajectory_indices()
    trajectory_batches, trajectory_times = [], []
    captured = 0

    def sample(count, _labels):
        """Reuse common noise chunks even when final class batches differ in size."""
        nonlocal captured
        noise = torch.randn(
            BATCH_SIZE,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
            generator=generator,
        )[:count]
        labels = torch.full((count,), label, device=device, dtype=torch.long)
        capture_count = min(NUM_TRAJECTORY - captured, count)
        frames, frame_times = [], []
        frame_index = 0

        def record_step(time, images):
            """Observe selected accepted states without extra score predictions."""
            nonlocal frame_index
            if frame_index in selected_indices:
                frames.append(images[:capture_count].detach().cpu().clone())
                frame_times.append(time)
            frame_index += 1

        generated = sde.sample(
            model,
            noise,
            steps=STEPS,
            solver=SOLVER,
            estimate_clean=ESTIMATE_CLEAN,
            classifier=classifier,
            labels=labels,
            guidance=guidance,
            time_min=score_state["algorithm"]["time_min"],
            time_embedding_scale=score_state["algorithm"]["time_embedding_scale"],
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
        evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
        progress=progress,
        metadata={
            "algorithm": "vp_classifier_guidance_comparison",
            "dependencies": dependencies,
            "training_algorithm": score_state["algorithm"],
            "split": SPLIT,
            "sampler": {
                "solver": SOLVER,
                "steps": STEPS,
                "estimate_clean": ESTIMATE_CLEAN,
                "class_id": label,
                "class_name": name,
                "guidance": guidance,
            },
            "comparison": {
                "initial_noise_seed": initial_noise_seed,
                "initial_noise_policy": "common noise stream in full batch chunks; each condition reuses its prefix",
                "reference_distribution": "matching real class",
                "trajectory_samples": NUM_TRAJECTORY,
                "trajectory_frames": len(selected_indices),
                "trajectory_timing": "state capture included in the first observed sampling batches",
            },
        },
        counted_models={"score_model": model, "guidance_classifier": classifier},
        conditional=True,
    )
    if trajectory_batches:
        image_rows = torch.cat(trajectory_batches)
        save_image_row_grid(
            image_rows,
            [f"Sample {index + 1}" for index in range(len(image_rows))],
            output_dir / "reverse_diffusion.png",
            title=f"VP {SOLVER}: {name}, {STEPS} intervals, guidance={guidance:g}",
            column_labels=[
                "Clean estimate" if time == 0 else f"t={time:.4g}"
                for time in trajectory_times
            ],
            dpi=120,
        )
    cost = json.loads((output_dir / "protocol.json").read_text())["sampling"]
    return {**metrics, "seconds_per_image": cost["seconds_per_image"]}


def _save_metrics(records, output_dir):
    """Save comparable class or strength/class summaries in the same formats."""
    (output_dir / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")
    metric_names = list(
        dict.fromkeys(name for record in records.values() for name in record)
    )
    with (output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", *metric_names])
        writer.writeheader()
        writer.writerows(
            {"condition": name, **record} for name, record in records.items()
        )
    save_metric_comparison(
        records,
        output_dir / "metrics.png",
        limits=evaluation_metric_limits(metric_names),
    )


def main():
    """Compare fixed-solver class guidance and independently judge generated classes."""
    if SOLVER not in ("euler", "heun", "reverse_sde"):
        raise ValueError("SOLVER must be 'euler', 'heun' or 'reverse_sde'.")
    if not isinstance(STEPS, int) or STEPS < 1:
        raise ValueError("STEPS must be a positive integer.")
    device = try_gpu()
    classifier, state = load_model(CHECKPOINT, device)
    model, score_state = load_model(SCORE_CHECKPOINT, device)
    class_names = state["data_config"]["classes"]
    if not classifier.noisy:
        raise ValueError(
            "CHECKPOINT must contain a classifier trained on noisy images."
        )
    if state["algorithm"]["sde"] != score_state["algorithm"]["sde"]:
        raise ValueError(
            "Score model and guidance classifier must use the same VP schedule."
        )
    if state["algorithm"]["time_min"] > score_state["algorithm"]["time_min"]:
        raise ValueError(
            "The classifier must cover the score model's sampling time range."
        )
    if (
        class_names != score_state["data_config"]["classes"]
        or len(class_names) != classifier.output.out_features
    ):
        raise ValueError(
            "Score model and guidance classifier must use the same class mapping."
        )
    dependencies = {
        "score_model": checkpoint_reference(SCORE_CHECKPOINT, score_state),
        "guidance_classifier": checkpoint_reference(CHECKPOINT, state),
    }
    evaluator, evaluator_state = load_model(CLASS_EVALUATOR, device)
    if evaluator.noisy or evaluator_state["data_config"]["classes"] != class_names:
        raise ValueError(
            "CLASS_EVALUATOR must be an independent clean classifier with matching classes."
        )
    dependencies["class_evaluator"] = checkpoint_reference(
        CLASS_EVALUATOR, evaluator_state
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
    references = _class_loaders(loader, class_names)
    conditions = [
        (label, name, reference)
        for label, (name, reference) in enumerate(
            zip(class_names, references, strict=True)
        )
    ]
    # This seed lies outside every SEED + batch_index range used for SDE increments.
    initial_noise_seed = SEED + len(loader)
    output_dir = prepare_evaluation_dir(OUTPUT_DIR / f"evaluation_cg_{SPLIT}")
    records = {}
    with tqdm(
        total=len(GUIDANCE_VALUES)
        * sum(len(reference) + 1 for _, _, reference in conditions),
        desc="VP class guidance comparison",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for guidance in GUIDANCE_VALUES:
            guidance_dir = output_dir / f"guidance_{guidance:g}"
            class_records = {}
            for label, name, reference in conditions:
                description = f"Class {label}: {name}"
                condition = f"Guidance {guidance:g} | {description}"
                progress.set_description(condition, refresh=False)
                class_records[description] = _evaluate_condition(
                    model,
                    score_state,
                    classifier,
                    reference,
                    label,
                    name,
                    guidance_dir / f"class_{label}",
                    guidance=guidance,
                    initial_noise_seed=initial_noise_seed,
                    dependencies=dependencies,
                    evaluator=evaluator,
                    progress=progress,
                )
                records[condition] = class_records[description]
            _save_metrics(class_records, guidance_dir)
            _save_metrics(records, output_dir)


if __name__ == "__main__":
    main()
