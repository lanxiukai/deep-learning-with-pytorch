"""Evaluate sr3_cdm with real observations or a generated-condition cascade.

Run 5.4_sr3_cdm.py first. LOW_CHECKPOINT=None uses real downsampled
observations. For a generated-condition cascade, train the foundation lesson
2.0_class_conditional_ddpm.py with IMAGE_SIZE=64 and a separate OUTPUT_DIR,
then set LOW_CHECKPOINT to its ema.pth. When CLASS_EVALUATOR is set, train it
first with classifiers.train_evaluator() using caller-owned settings.
"""

import torch

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.evaluation import evaluate_super_resolution
from dl_utils.diffusion.sr3 import (
    sample_sr3,
    spatial_condition,
    validate_cascade_conditioner,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/sr3_cdm/latest.pth"
LOW_CHECKPOINT = None  # Set to the separately trained 64px conditional DDPM checkpoint.
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/classifiers/clean/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 16
SPLIT = "validation"
# None reuses the retrained condition ablation; an explicit mode is an inference diagnostic.
CONDITION_MODE = None  # aligned, shuffled or removed
LOW_STEPS = 50
LOW_METHOD = "ddim"
LOW_ETA = 0.0  # Low-resolution DDIM only: 0 is deterministic; (0, 1] adds noise.
LOW_GUIDANCE = 1.0
STEPS = 50
AUGMENTATION_LEVEL = 0.0


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    augmentation = state["algorithm"]["condition_augmentation"]
    if AUGMENTATION_LEVEL > augmentation["max_strength"]:
        raise ValueError(
            "Choose an augmentation level covered by this model's training recipe."
        )
    training_mode = state["algorithm"]["condition_mode"]
    condition_mode = training_mode if CONDITION_MODE is None else CONDITION_MODE
    counted_models = {"generator": model}
    upstream_reference = None
    diffusion = GaussianDiffusion(**state["diffusion"]).to(device)
    evaluator = None
    if CLASS_EVALUATOR is not None:
        evaluator, _ = load_model(CLASS_EVALUATOR, device)
    low_sampler = None
    if LOW_CHECKPOINT is not None:
        low_model, low_state = load_model(LOW_CHECKPOINT, device)
        validate_cascade_conditioner(low_model, low_state, state)
        counted_models["upstream"] = low_model
        upstream_reference = checkpoint_reference(LOW_CHECKPOINT, low_state)
        low_diffusion = GaussianDiffusion(**low_state["algorithm"]["diffusion"]).to(
            device
        )

        def generate_low(count, labels):
            size = low_model.sample_size
            noise = torch.randn(count, 3, size, size, device=device)
            return low_diffusion.sample(
                low_model,
                noise,
                labels=labels if low_model.num_classes is not None else None,
                steps=LOW_STEPS,
                method=LOW_METHOD,
                eta=LOW_ETA,
                guidance=LOW_GUIDANCE,
            )

        low_sampler = generate_low

    def sample(low, labels):
        size = model.network.sample_size
        noise = torch.randn(len(low), 3, size, size, device=device)
        return sample_sr3(
            model,
            diffusion,
            noise,
            low,
            labels,
            steps=STEPS,
            augmentation_level=AUGMENTATION_LEVEL,
        )

    evaluate_super_resolution(
        model,
        make_loader(
            root=evaluation_data_root(state, DATA_DIR),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            split=SPLIT,
        ),
        sample,
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        low_sampler=low_sampler,
        class_evaluator=evaluator,
        seed=SEED,
        num_preview=NUM_PREVIEW,
        condition_transform=lambda low, labels: spatial_condition(low, condition_mode),
        paired=condition_mode == "aligned",
        counted_models=counted_models,
        metadata={
            "split": SPLIT,
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "upstream_checkpoint": upstream_reference,
            "training_condition_mode": training_mode,
            "inference_condition_mode": condition_mode,
            "condition_intervention": CONDITION_MODE is not None,
            "sampling": {
                "method": "sr3 merged-grid ancestral",
                "steps": STEPS,
                "variance": "beta; clean endpoint zero",
                "augmentation_level": AUGMENTATION_LEVEL,
            },
            "upstream_sampling": None
            if LOW_CHECKPOINT is None
            else {
                "steps": LOW_STEPS,
                "method": LOW_METHOD,
                "eta": LOW_ETA,
                "guidance": LOW_GUIDANCE,
            },
            "training_algorithm": state["algorithm"],
        },
    )


if __name__ == "__main__":
    main()
