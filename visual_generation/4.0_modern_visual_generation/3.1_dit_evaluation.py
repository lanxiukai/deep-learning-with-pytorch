"""Generate a class grid with DiT and its frozen KL decoder.

Set FULL_EVALUATION to score the full validation split with the shared RGB metrics.
"""

from dl_utils.diffusion.checkpoints import load_latent_generator
from dl_utils.diffusion.ddpm import LearnedVarianceDiffusion
from dl_utils.diffusion.evaluation import evaluate_latent_samples
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/dit/latest.pth"
STEPS = 50
METHOD = "ddim"
ETA = 0.0
GUIDANCE = 1.0
FULL_EVALUATION = False
DATA_DIR = None  # Optional override for the validation dataset.


def main():
    device = try_gpu()
    model, codec, state = load_latent_generator(CHECKPOINT, device, task="dit")
    diffusion = LearnedVarianceDiffusion(**state["diffusion"]).to(device)
    evaluate_latent_samples(
        model,
        codec,
        state,
        CHECKPOINT.parent,
        diffusion.sample,
        full_evaluation=FULL_EVALUATION,
        data_root=DATA_DIR,
        method=METHOD,
        steps=diffusion.num_steps if METHOD == "ddpm" else STEPS,
        eta=ETA,
        clip_x0=None,
        guidance=GUIDANCE,
    )


if __name__ == "__main__":
    main()
