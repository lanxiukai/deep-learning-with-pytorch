"""Evaluate held-out reconstructions from the frozen KL codec.

Run 1.0_kl_autoencoder.py first to create CHECKPOINT. Reconstruction LPIPS
requires pretrained weights.
"""

from dl_utils.diffusion.checkpoints import checkpoint_reference, load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.kl_autoencoder import evaluate_reconstruction
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 16
SPLIT = "validation"


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    recipe = state["algorithm"]
    evaluate_reconstruction(
        model,
        make_loader(
            root=evaluation_data_root(state, DATA_DIR),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            split=SPLIT,
        ),
        CHECKPOINT.parent / f"evaluation_{SPLIT}",
        seed=SEED,
        num_preview=NUM_PREVIEW,
        metadata={
            "split": SPLIT,
            "checkpoint": checkpoint_reference(CHECKPOINT, state),
            "training_algorithm": recipe,
        },
    )


if __name__ == "__main__":
    main()
