"""Check held-out accuracy of the noisy VP guidance classifier."""

import json

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.classifiers import classifier_metrics
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.reporting import save_classifier_panels
from dl_utils.diffusion.score_sde import VPSDE
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/noisy_classifier/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
SPLIT = "validation"
NOISE_TIMES = (0.001, 0.2, 0.5, 0.9)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(CHECKPOINT, device)
    output = CHECKPOINT.parent / f"evaluation_{SPLIT}"
    reset_dir(output)
    metrics = classifier_metrics(
        model,
        make_loader(
            root=evaluation_data_root(state, DATA_DIR),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            split=SPLIT,
        ),
        device,
        VPSDE(**state["algorithm"].get("sde", {})),
        noise_times=NOISE_TIMES,
        seed=SEED,
    )
    (output / "metrics.json").write_text(
        json.dumps({"split": SPLIT, "metrics": metrics}, indent=2) + "\n"
    )
    save_classifier_panels(metrics, output)


if __name__ == "__main__":
    main()
