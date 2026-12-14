"""Compare SiT ODE and reverse SDE samples with the same noise and decoder.

The default SiT and KL codec have 32.525 M and 3.617 M parameters,
for 36.142 M loaded generation parameters.

The default ODE uses 25 Heun intervals and 50 velocity evaluations before CFG.
Each SDE uses 49 reverse steps and one final clean estimate.

The ODE grid is samples.png. Each sde_c_* directory holds a class-conditional
SDE grid. FULL_EVALUATION scores the validation split for each sampler.
"""

from dl_utils.diffusion.checkpoints import load_latent_generator
from dl_utils.diffusion.evaluation import evaluate_latent_samples
from dl_utils.diffusion.flow_matching import sample_sit, sample_sit_sde
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/sit/latest.pth"
STEPS = 50  # Velocity evaluations before CFG, including the SDE's clean estimate.
SOLVER = "heun"  # ODE: "euler" or "heun".
GUIDANCE = 1.75  # ODE only. The SDE uses the class velocity directly.
SDE_C_VALUES = (0, 0.5, 1)
FULL_EVALUATION = False
DATA_DIR = None  # Optional override for the validation dataset.


def main():
    device = try_gpu()
    model, codec, state = load_latent_generator(CHECKPOINT, device)

    def generate(sampler, output_dir, title, **options):
        evaluate_latent_samples(
            model,
            codec,
            state,
            output_dir,
            sampler,
            title=title,
            full_evaluation=FULL_EVALUATION,
            data_root=DATA_DIR,
            time_embedding_scale=state["algorithm"]["time_embedding_scale"],
            **options,
        )

    generate(
        sample_sit,
        CHECKPOINT.parent,
        f"SiT ODE ({SOLVER.title()})",
        steps=STEPS // 2 if SOLVER == "heun" else STEPS,
        solver=SOLVER,
        guidance=GUIDANCE,
    )
    for c in SDE_C_VALUES:
        generate(
            sample_sit_sde,
            CHECKPOINT.parent / f"sde_c_{c}",
            f"SiT SDE (c = {c})",
            steps=STEPS,
            c=c,
        )


if __name__ == "__main__":
    main()
