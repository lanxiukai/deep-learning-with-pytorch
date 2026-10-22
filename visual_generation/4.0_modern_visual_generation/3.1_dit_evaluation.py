"""Sample dit in the frozen codec space and evaluate decoded RGB images."""

import torch

from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.modern.checkpoints import load_codec, load_model
from dl_utils.modern.learned_variance import LearnedVarianceDiffusion

CHECKPOINT = infer_project_root() / "output/diffusion/dit/latest.pth"
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
SPLIT = "validation"
STEPS = 50
METHOD = "ddim"
GUIDANCE = 1.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    codec, _ = load_codec(CODEC_CHECKPOINT, device)
    scale = state["latent_scale"]
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    diffusion = LearnedVarianceDiffusion(num_steps=state["diffusion_steps"]).to(device)

    def sample(count, labels):
        noise = torch.randn(
            count,
            model.in_channels,
            model.sample_size,
            model.sample_size,
            device=device,
        )
        latents = diffusion.sample(
            model,
            noise,
            steps=STEPS,
            method=METHOD,
            labels=labels,
            guidance=GUIDANCE,
            clip_x0=None,
        )
        return codec.decode_latent(latents, latent_scale=scale)

    evaluate_generation(
        model,
        make_loader(split=SPLIT),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        evaluator,
    )


if __name__ == "__main__":
    main()
