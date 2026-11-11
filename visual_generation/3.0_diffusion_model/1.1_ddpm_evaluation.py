"""Evaluate the DDPM EMA model and visualize descending-time DDIM trajectories.

Model geometry and the training noise schedule come from ema.pth, including the
current 850-step training configuration. STEPS controls inference steps separately.
DDIM runs also save ddim_reverse_diffusion.png from the first evaluation batch,
reusing its sampling states without additional model predictions.
"""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.reporting import ddim_trajectory_timesteps
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/ddpm/ema.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
METHOD = "ddim"
STEPS = 50
ETA = 0.0  # DDIM only: 0 is deterministic; (0, 1] adds fresh noise.
# Capture up to this many samples from the first batch; 0 disables the plot.
NUM_TRAJECTORY = 4
TRAJECTORY_FRAMES = 8


def _save_ddim_trajectory(trajectory, time_steps, output_path):
    """Plot actual x_t states with one sample per row and descending t per column."""
    image_rows = torch.stack([trajectory[step] for step in time_steps], dim=1)
    save_image_row_grid(
        image_rows,
        [f"Sample {index + 1}" for index in range(len(image_rows))],
        output_path,
        title=f"DDIM reverse diffusion ({STEPS} steps, eta={ETA:g})",
        column_labels=[
            f"t={step}" if step >= 0 else "t=-1 (clean)" for step in time_steps
        ],
        dpi=120,
    )


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    diffusion = GaussianDiffusion(**state["algorithm"]["diffusion"]).to(device)
    output_dir = CHECKPOINT.parent / f"evaluation_{SPLIT}"
    trajectory_times = (
        ddim_trajectory_timesteps(diffusion, STEPS, TRAJECTORY_FRAMES)
        if METHOD == "ddim" and NUM_TRAJECTORY > 0
        else []
    )
    trajectory = {}

    def record_step(time_step, images):
        if time_step in trajectory_times:
            trajectory[time_step] = images[:NUM_TRAJECTORY].detach().cpu().clone()

    def sample(count, labels):
        noise = torch.randn(
            count, model.in_channels, model.sample_size, model.sample_size, device=device
        )
        return diffusion.sample(
            model,
            noise,
            method=METHOD,
            steps=STEPS,
            eta=ETA,
            on_step=record_step if trajectory_times and not trajectory else None,
        )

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
        seed=SEED,
        num_preview=NUM_PREVIEW,
    )
    if trajectory:
        _save_ddim_trajectory(
            trajectory, trajectory_times, output_dir / "ddim_reverse_diffusion.png"
        )


if __name__ == "__main__":
    main()
