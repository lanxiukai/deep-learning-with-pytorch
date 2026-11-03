"""Compare trained DMD2 grids with full and matched-NFE EDM teacher sampling.

Run 8.0_dmd2.py first to create CHECKPOINT.
Train CLASS_EVALUATOR first. Train a separate four-step checkpoint and add it
to ADDITIONAL_CHECKPOINTS to compare one-step and four-step students. Changing
an inference grid does not turn a one-step checkpoint into a four-step model.
"""

import json

import torch

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.edm import (
    sample_edm,
    student_rollout,
    validate_edm_teacher,
    validate_student_sigmas,
)
from dl_utils.diffusion.evaluation import evaluate_generation, prepare_evaluation_dir
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_metric_comparison
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/dmd2/latest.pth"
ADDITIONAL_CHECKPOINTS = {}  # For example: {"four_step": Path(".../latest.pth")}.
TEACHER_CHECKPOINT = None
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SPLIT = "validation"
TEACHER_STEPS = 50


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    teacher_path = (
        CHECKPOINT.parent / state["teacher_checkpoint"]
        if TEACHER_CHECKPOINT is None
        else TEACHER_CHECKPOINT
    )
    teacher, teacher_state = load_model(teacher_path, device)
    teacher_reference = checkpoint_reference(teacher_path, teacher_state)
    students = [("student", CHECKPOINT, model, state)]
    for name, path in ADDITIONAL_CHECKPOINTS.items():
        if (
            not name
            or name in (".", "..", "student")
            or any(character in name for character in "/\\")
        ):
            raise ValueError(
                "Additional checkpoint names must be unique directory names."
            )
        extra_model, extra_state = load_model(path, device)
        students.append((name, path, extra_model, extra_state))
    for _, _, student, student_state in students:
        if student_state["algorithm"]["task"] != "dmd2":
            raise ValueError(
                "Every comparison checkpoint must contain a DMD2 student recipe."
            )
        if student_state["kind"] != "edm" or "student_sigmas" not in student_state:
            raise ValueError("DMD2 evaluation requires a trained student sigma grid.")
        if student_state["teacher_reference"] != teacher_reference:
            raise ValueError("Every student must use this exact distillation teacher.")
        if student.config() != teacher.config():
            raise ValueError("Student and teacher model configurations must match.")
        validate_edm_teacher(
            teacher,
            teacher_state,
            num_classes=student.network.num_classes,
            classes=student_state["data_config"]["classes"],
        )
        validate_student_sigmas(torch.tensor(student_state["student_sigmas"]))
    if not isinstance(TEACHER_STEPS, int) or TEACHER_STEPS < 1:
        raise ValueError("TEACHER_STEPS must be positive.")
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
    )
    size = model.network.sample_size
    records = {}
    output = CHECKPOINT.parent / f"comparison_{SPLIT}"
    prepare_evaluation_dir(output)
    budgets = {}
    for name, path, student, student_state in students:
        sigmas = torch.tensor(student_state["student_sigmas"], device=device)
        recipe = student_state["algorithm"]
        sigma_min = recipe["fake_score_noise"]["min"]
        rho = recipe["rho"]
        budget = len(sigmas)
        # Different student grids get their own direct-teacher comparison.
        budgets[(budget, sigma_min, float(sigmas[0]), rho)] = None

        def sample(count, labels, student=student, sigmas=sigmas):
            noise = torch.randn(count, 3, size, size, device=device)
            return student_rollout(student, noise, labels, sigmas)

        records[f"{name}_nfe_{budget}"] = evaluate_generation(
            student,
            loader,
            sample,
            CHECKPOINT.parent / f"evaluation_{SPLIT}"
            if name == "student"
            else output / name,
            evaluator,
            seed=SEED,
            num_preview=NUM_PREVIEW,
            metadata={
                "algorithm": "dmd2",
                "checkpoint": checkpoint_reference(path, student_state),
                "teacher_reference": teacher_reference,
                "split": SPLIT,
                "sampler": {
                    "name": "student_rollout",
                    "student_sigmas": sigmas.tolist(),
                },
                "training_recipe": recipe,
            },
            counted_models={"generator": student},
            conditional=True,
        )

    for index, (budget, sigma_min, sigma_max, rho) in enumerate(budgets):
        for suffix, solver, steps in (
            ("full_heun", "heun", TEACHER_STEPS),
            (f"euler_nfe_{budget}", "euler", budget),
        ):
            name = f"teacher_{suffix}_grid_{index}"

            def sample_teacher(
                count,
                labels,
                solver=solver,
                steps=steps,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                rho=rho,
            ):
                noise = torch.randn(count, 3, size, size, device=device)
                return sample_edm(
                    teacher,
                    noise,
                    labels,
                    steps=steps,
                    solver=solver,
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                    rho=rho,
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
                        "sigma_min": sigma_min,
                        "sigma_max": sigma_max,
                        "rho": rho,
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
