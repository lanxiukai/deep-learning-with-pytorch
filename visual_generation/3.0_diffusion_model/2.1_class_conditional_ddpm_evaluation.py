"""Evaluate the conditional DDPM EMA model and visualize CFG generation.

Model geometry and the training noise schedule come from ema.pth. Class-row
previews and descending-time DDIM trajectories reuse evaluation samples without
additional model predictions. Row labels identify requested classes.

Run 2.0_class_conditional_ddpm.py before this entry to create CHECKPOINT.
Category accuracy is disabled by default. To enable it, train the independent
evaluator with python -m dl_utils.diffusion.classifiers, then set CLASS_EVALUATOR
to output/diffusion/class_evaluator/latest.pth.
"""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import CLASSES, evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.reporting import ddim_trajectory_timesteps
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/class_conditional_ddpm/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
# Extra plots reuse evaluated samples; 0 disables the corresponding plot.
PREVIEW_SAMPLES_PER_CLASS = 4
TRAJECTORY_SAMPLES_PER_CLASS = 1  # DDIM only.
TRAJECTORY_FRAMES = 8
SPLIT = "validation"
METHOD = "ddim"
STEPS = 50
ETA = 0.0  # DDIM only: 0 is deterministic; (0, 1] adds fresh noise.
GUIDANCE = 3.0
# Optional category accuracy: set to output/diffusion/class_evaluator/latest.pth
# after training the independent evaluator.
CLASS_EVALUATOR = None


def _select_class_samples(labels, counts, limit):
    """Reserve the first available samples of each requested class across batches."""
    if all(count >= limit for count in counts):
        return []
    selected = []
    for index, label in enumerate(labels.tolist()):
        if counts[label] < limit:
            selected.append((index, label))
            counts[label] += 1
    return selected


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)
    evaluator = None
    if CLASS_EVALUATOR is not None:
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    output_dir = CHECKPOINT.parent / f"evaluation_{SPLIT}"
    class_names = state["data_config"].get("classes", CLASSES)
    previews = [[] for _ in class_names]
    preview_counts = [0] * len(class_names)
    trajectory_times = (
        ddim_trajectory_timesteps(diffusion, STEPS, TRAJECTORY_FRAMES)
        if METHOD == "ddim" and TRAJECTORY_SAMPLES_PER_CLASS > 0
        else []
    )
    trajectory = {step: [] for step in trajectory_times}
    trajectory_counts = [0] * len(class_names)
    trajectory_labels = []

    def sample(count, labels):
        preview_selection = _select_class_samples(
            labels, preview_counts, PREVIEW_SAMPLES_PER_CLASS
        )
        trajectory_selection = (
            _select_class_samples(
                labels, trajectory_counts, TRAJECTORY_SAMPLES_PER_CLASS
            )
            if trajectory_times
            else []
        )
        indices = [index for index, _ in trajectory_selection]

        def record_step(time_step, images):
            if time_step in trajectory:
                trajectory[time_step].append(images[indices].detach().cpu().clone())

        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
        )
        generated = diffusion.sample(
            model,
            noise,
            method=METHOD,
            steps=STEPS,
            eta=ETA,
            labels=labels,
            guidance=GUIDANCE,
            on_step=record_step if indices else None,
        )
        for index, label in preview_selection:
            previews[label].append(generated[index].detach().cpu().clone())
        trajectory_labels.extend(label for _, label in trajectory_selection)
        return generated

    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
        image_size=model.sample_size,
    )
    evaluate_generation(
        model,
        loader,
        sample,
        output_dir,
        evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
    )
    # Group by requested class; these samples have independent initial noise.
    class_rows = [
        (name, images)
        for name, images in zip(class_names, previews, strict=True)
        if images
    ]
    if class_rows:
        columns = min(len(images) for _, images in class_rows)
        save_image_row_grid(
            [images[:columns] for _, images in class_rows],
            [name for name, _ in class_rows],
            output_dir / "class_samples.png",
            title=f"{METHOD.upper()} class-conditional samples (CFG={GUIDANCE:g})",
            column_labels=[f"Sample {index + 1}" for index in range(columns)],
            dpi=120,
        )
    if trajectory_labels:
        # Each row tracks the same sample; arrange rows in checkpoint class order.
        order = sorted(range(len(trajectory_labels)), key=trajectory_labels.__getitem__)
        image_rows = torch.stack(
            [torch.cat(trajectory[step]) for step in trajectory_times], dim=1
        )[order]
        save_image_row_grid(
            image_rows,
            [class_names[trajectory_labels[index]] for index in order],
            output_dir / "ddim_reverse_diffusion.png",
            title=f"DDIM reverse diffusion ({STEPS} steps, eta={ETA:g}, CFG={GUIDANCE:g})",
            column_labels=[
                f"t={step}" if step >= 0 else "t=-1 (clean)"
                for step in trajectory_times
            ],
            dpi=120,
        )


if __name__ == "__main__":
    main()
