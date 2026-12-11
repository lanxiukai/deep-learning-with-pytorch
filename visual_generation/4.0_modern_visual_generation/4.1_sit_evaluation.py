"""Generate a class grid with SiT and its frozen KL decoder.

Set FULL_EVALUATION to score the full validation split with the shared RGB metrics.
"""

from dl_utils.diffusion.checkpoints import load_latent_generator
from dl_utils.diffusion.evaluation import evaluate_latent_samples
from dl_utils.diffusion.flow_matching import sample_sit
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/sit/latest.pth"
STEPS = 50
SOLVER = "heun"
GUIDANCE = 1.0
FULL_EVALUATION = False
DATA_DIR = None  # Optional override for the validation dataset.


def main():
    device = try_gpu()
    model, codec, state = load_latent_generator(CHECKPOINT, device, task="sit")
    evaluate_latent_samples(
        model,
        codec,
        state,
        CHECKPOINT.parent,
        sample_sit,
        full_evaluation=FULL_EVALUATION,
        data_root=DATA_DIR,
        steps=STEPS,
        solver=SOLVER,
        time_embedding_scale=state["algorithm"]["time_embedding_scale"],
        guidance=GUIDANCE,
    )


if __name__ == "__main__":
    main()
