"""Check held-out accuracy of the independent clean-image classifier."""

import json

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.classifier_evaluation import classifier_metrics
from dl_utils.diffusion.data import make_loader
from dl_utils.filesystem.project_root import infer_project_root

CHECKPOINT = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
SPLIT = "validation"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(CHECKPOINT, device)
    metrics = classifier_metrics(model, make_loader(split=SPLIT), device)
    output = CHECKPOINT.parent / f"evaluation_{SPLIT}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps({"split": SPLIT, "metrics": metrics}, indent=2) + "\n"
    )
    print(metrics)


if __name__ == "__main__":
    main()
