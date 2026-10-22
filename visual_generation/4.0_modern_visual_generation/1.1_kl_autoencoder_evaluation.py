"""Evaluate held-out reconstructions from the frozen KL codec."""

import torch

from dl_utils.diffusion.data import make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.modern.autoencoder_evaluation import evaluate_reconstruction
from dl_utils.modern.checkpoints import load_model

CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
SPLIT = "validation"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)
    evaluate_reconstruction(
        model, make_loader(split=SPLIT), CHECKPOINT.parent / f"evaluation_{SPLIT}"
    )


if __name__ == "__main__":
    main()
