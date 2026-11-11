"""Compare a CD student's one/few-step sampling with its exact frozen teacher.

Run 6.0_consistency_distillation.py and train CLASS_EVALUATOR first. Every
comparison uses the same split, labels, initial-noise seed and sample count.
Small-budget teacher Euler runs match the student's actual denoiser NFE;
the full Heun teacher is also reported with its measured cost.
"""

import json

import torch

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.edm import sample_consistency, sample_edm, validate_edm_teacher
from dl_utils.diffusion.evaluation import evaluate_generation, prepare_evaluation_dir
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_metric_comparison
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = (
    infer_project_root() / "output/diffusion/consistency_distillation/latest.pth"
)
TEACHER_CHECKPOINT = None  # None resolves the relative path saved by training.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
STEPS = 1
STUDENT_STEPS = (1, 2, 4)
TEACHER_STEPS = 50


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    recipe = state["algorithm"]
    if state["kind"] != "consistency":
        raise ValueError("CHECKPOINT must contain a consistency student.")
    teacher_path = (
        CHECKPOINT.parent / state["teacher_checkpoint"]
        if TEACHER_CHECKPOINT is None
        else TEACHER_CHECKPOINT
    )
    teacher, teacher_state = load_model(teacher_path, device)
    teacher_reference = checkpoint_reference(teacher_path, teacher_state)
    if state["teacher_reference"] != teacher_reference:
        raise ValueError(
            "The evaluation teacher differs from the distillation teacher."
        )
    validate_edm_teacher(
        teacher,
        teacher_state,
        num_classes=model.network.num_classes,
        classes=state["data_config"]["classes"],
    )
    if teacher.network.config() != model.network.config():
        raise ValueError("Teacher and consistency student architectures must match.")
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
    )
    steps_to_compare = tuple(dict.fromkeys((STEPS, *STUDENT_STEPS)))
    if any(not isinstance(value, int) or value < 1 for value in steps_to_compare):
        raise ValueError("Student step counts must be positive integers.")
    if not isinstance(TEACHER_STEPS, int) or TEACHER_STEPS < 1:
        raise ValueError("TEACHER_STEPS must be positive.")
    size = model.network.sample_size
    records = {}
    output = CHECKPOINT.parent / f"comparison_{SPLIT}"
    prepare_evaluation_dir(output)

    for steps in steps_to_compare:

        def sample_student(count, labels, steps=steps):
            noise = torch.randn(count, 3, size, size, device=device)
            return sample_consistency(model, noise, labels, steps=steps)

        records[f"student_nfe_{steps}"] = evaluate_generation(
            model,
            loader,
            sample_student,
            CHECKPOINT.parent / f"evaluation_{SPLIT}"
            if steps == STEPS
            else output / f"student_nfe_{steps}",
            evaluator,
            seed=SEED,
            num_preview=NUM_PREVIEW,
            metadata={
                "algorithm": "consistency_distillation",
                "checkpoint": checkpoint_reference(CHECKPOINT, state),
                "teacher_reference": teacher_reference,
                "training_recipe": recipe,
                "split": SPLIT,
                "sampler": {
                    "name": "consistency",
                    "steps": steps,
                    "sigma_min": model.sigma_min,
                    "sigma_max": model.sigma_max,
                    "rho": model.rho,
                },
                "endpoint": "sigma_min; multistep adds sqrt(sigma^2 - sigma_min^2) noise",
            },
            counted_models={"generator": model},
            conditional=True,
        )

    for name, solver, steps in (
        ("teacher_full_heun", "heun", TEACHER_STEPS),
        *((f"teacher_euler_nfe_{value}", "euler", value) for value in steps_to_compare),
    ):

        def sample_teacher(count, labels, solver=solver, steps=steps):
            noise = torch.randn(count, 3, size, size, device=device)
            return sample_edm(
                teacher,
                noise,
                labels,
                steps=steps,
                solver=solver,
                sigma_min=model.sigma_min,
                sigma_max=model.sigma_max,
                rho=model.rho,
            )

        records[name] = evaluate_generation(
            teacher,
            loader,
            sample_teacher,
            output / name,
            evaluator,
            seed=SEED,
            num_preview=NUM_PREVIEW,
            metadata={
                "algorithm": "edm_teacher_baseline",
                "checkpoint": teacher_reference,
                "split": SPLIT,
                "sampler": {
                    "name": solver,
                    "steps": steps,
                    "sigma_min": model.sigma_min,
                    "sigma_max": model.sigma_max,
                    "rho": model.rho,
                },
                "comparison": "direct small-NFE teacher"
                if solver == "euler"
                else "full teacher",
            },
            counted_models={"generator": teacher},
            conditional=True,
        )
    (output / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")
    save_metric_comparison(
        records,
        output / "metrics.png",
        limits=evaluation_metric_limits(
            name for record in records.values() for name in record
        ),
    )


if __name__ == "__main__":
    main()
