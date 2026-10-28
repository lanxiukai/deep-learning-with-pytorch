"""Evaluate the conditional DDPM EMA model and visualize CFG generation.

Model geometry and the training noise schedule come from ema.pth. The preview
shows one square grid per class and one for the null label (unconditional
generation). Real-class previews and descending-time DDIM trajectories reuse
evaluation samples; only the null-label preview needs additional predictions.
Metrics use real-class evaluation samples, excluding the null-label preview.

Run 2.0_class_conditional_ddpm.py before this entry to create CHECKPOINT.
Category accuracy is disabled by default. To enable it, train the independent
evaluator with python -m dl_utils.diffusion.classifiers, then set CLASS_EVALUATOR
to output/diffusion/class_evaluator/latest.pth.
"""

import torch
from torchvision.utils import make_grid

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import CLASSES, evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.reporting import ddim_trajectory_timesteps
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot._backend import pyplot as plt
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/class_conditional_ddpm/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
# Each class and the null label get a 4 x 4 panel; 0 disables the sample grid.
PREVIEW_GRID_SIZE = 4
# DDIM trajectories show real classes only; 0 disables this plot.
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


def _save_class_previews(image_groups, group_labels, output_path):
    """Arrange square class grids into two columns, with the null label last."""
    rows = (len(image_groups) + 1) // 2
    with plt.ioff():
        fig, axes = plt.subplots(
            rows, 2, figsize=(12, 6 * rows), squeeze=False, layout="constrained"
        )
        try:
            for axis in axes.flat:
                axis.set_axis_off()
            for axis, images, label in zip(
                axes.flat, image_groups, group_labels, strict=False
            ):
                if images:
                    grid = make_grid(
                        torch.stack(images).float(),
                        nrow=PREVIEW_GRID_SIZE,
                        normalize=True,
                        value_range=(-1, 1),
                    )
                    axis.imshow(grid.permute(1, 2, 0).numpy())
                axis.set_title(label)
            fig.suptitle(f"{METHOD.upper()} samples (class CFG={GUIDANCE:g})")
            fig.savefig(output_path, dpi=120)
        finally:
            plt.close(fig)


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)
    evaluator = None
    if CLASS_EVALUATOR is not None:
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    output_dir = CHECKPOINT.parent / f"evaluation_{SPLIT}"
    class_names = state["data_config"].get("classes", CLASSES)
    preview_count = PREVIEW_GRID_SIZE**2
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
        preview_selection = _select_class_samples(labels, preview_counts, preview_count)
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
        num_preview=0,  # Save the grouped preview below instead of the default grid.
    )
    if preview_count:
        unconditional = []
        # Isolate extra preview randomness from the evaluation's random stream.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for start in range(0, preview_count, BATCH_SIZE):
                noise = torch.randn(
                    min(BATCH_SIZE, preview_count - start),
                    model.in_channels,
                    model.sample_size,
                    model.sample_size,
                    device=device,
                )
                # labels=None uses the null embedding at index model.num_classes.
                generated = diffusion.sample(
                    model,
                    noise,
                    method=METHOD,
                    steps=STEPS,
                    eta=ETA,
                    labels=None,
                    guidance=1.0,
                )
                unconditional.extend(generated.detach().cpu())
        _save_class_previews(
            [*previews, unconditional],
            [f"Class {index}: {name}" for index, name in enumerate(class_names)]
            + [f"Class {model.num_classes}: unconditional (null label)"],
            output_dir / "samples.png",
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
