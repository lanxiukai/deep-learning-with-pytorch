"""Train and validate an independent plain residual AFHQ category evaluator.

Run from the repository root after preparing the AFHQv2 cache. The diffusion
generation evaluation entries reuse the resulting EMA checkpoint. Validation
accuracy on real images establishes the evaluator's own category reliability;
it does not establish the quality of a generation model.
Training and evaluation each use one separate progress bar.
The clean/ subdirectory keeps evaluator weights, training logs and held-out reports.
Training checkpoints keep only the latest full recovery state.
"""

import torch

from dl_utils.diffusion.classifiers import (
    ImageClassifier,
    evaluate_evaluator,
    train_evaluator,
)
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/classifiers"
BATCH_SIZE = 32
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
WIDTH = 64
EPOCHS = 60
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
EMA_DECAY = 0.999
SEED = 42
EVALUATION_SEED = 123
RESUME_FROM = None  # Full training checkpoint; EPOCHS remains the total budget.
SPLIT = "validation"  # Use test only for a final, fixed evaluation protocol.


def main():
    if SPLIT not in ("validation", "test"):
        raise ValueError("SPLIT must be validation or test.")
    torch.manual_seed(SEED)
    model_dir = OUTPUT_DIR / "clean"
    device = try_gpu()
    training_loader = make_loader(
        root=DATA_DIR,
        split="train",
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
    )
    evaluation_loader = make_loader(
        root=DATA_DIR,
        split=SPLIT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment=False,
        shuffle=False,
    )
    checkpoint = train_evaluator(
        ImageClassifier(num_classes=NUM_CLASSES, width=WIDTH, noisy=False),
        training_loader,
        device,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        ema_decay=EMA_DECAY,
        seed=SEED,
        output_dir=model_dir,
        data_root=DATA_DIR,
        augment=HORIZONTAL_FLIP,
        resume_from=RESUME_FROM,
    )
    evaluate_evaluator(
        checkpoint,
        evaluation_loader,
        device,
        output_dir=model_dir / f"evaluation_{SPLIT}",
        split=SPLIT,
        noise_times=(0.0,),
        seed=EVALUATION_SEED,
    )
    return checkpoint


if __name__ == "__main__":
    main()
