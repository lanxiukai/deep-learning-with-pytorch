"""Generate a class grid with DDIM sampling from DiT's noise predictions.

The default DiT and KL codec have 32.531 M and 3.617 M parameters,
for 36.148 M loaded generation parameters.

The default preview uses 50 DDIM steps with ETA=1.0 and GUIDANCE=1.75 and
saves samples.png. FULL_EVALUATION scores the full AFHQv2 validation split
with the shared RGB metrics.
"""

from dl_utils.diffusion.checkpoints import load_latent_generator
from dl_utils.diffusion.ddim import DiffusionSchedule
from dl_utils.diffusion.evaluation import evaluate_latent_samples
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/dit/latest.pth"
STEPS = 50
ETA = 1.0
GUIDANCE = 1.75
FULL_EVALUATION = False
DATA_DIR = None  # Optional override for the validation dataset.


def main():
    device = try_gpu()
    model, codec, state = load_latent_generator(CHECKPOINT, device)
    diffusion = DiffusionSchedule(**state["diffusion"]).to(device)
    evaluate_latent_samples(
        model,
        codec,
        state,
        CHECKPOINT.parent,
        diffusion.sample_ddim,
        description="DiT (DDIM)",
        full_evaluation=FULL_EVALUATION,
        data_root=DATA_DIR,
        steps=STEPS,
        eta=ETA,
        clip_x0=None,
        guidance=GUIDANCE,
    )


if __name__ == "__main__":
    main()
