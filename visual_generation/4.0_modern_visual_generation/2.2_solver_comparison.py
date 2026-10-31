"""Compare fixed Heun and DPM-Solver++ settings on the same conditional EDM.

Run 2.0_edm.py first to create CHECKPOINT.
Train CLASS_EVALUATOR first with classifiers.train_evaluator(),
passing the training configuration from the caller.
"""

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.diffusion.edm import sample_dpmpp, sample_edm
from dl_utils.diffusion.evaluation import evaluate_generation
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_metric_comparison
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
CLASS_EVALUATOR = infer_project_root() / "output/diffusion/class_evaluator/latest.pth"
# Evaluation configuration; None reuses the training dataset path.
DATA_DIR = None
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 123
NUM_PREVIEW = 64
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0
SPLIT = "validation"
STEPS = 25


def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    evaluator, _ = load_model(CLASS_EVALUATOR, device)
    size = model.network.sample_size

    def heun(count, labels):
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_edm(
            model,
            noise,
            labels,
            steps=STEPS,
            sigma_min=SIGMA_MIN,
            sigma_max=SIGMA_MAX,
            rho=RHO,
        )

    def dpmpp(count, labels):
        noise = torch.randn(count, 3, size, size, device=device)
        return sample_dpmpp(
            model,
            noise,
            labels=labels,
            steps=STEPS,
            sigma_min=SIGMA_MIN,
            sigma_max=SIGMA_MAX,
        )

    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        split=SPLIT,
    )
    output = CHECKPOINT.parent / f"solver_comparison_{SPLIT}"
    reset_dir(output)
    with tqdm(
        total=2 * (len(loader) + 1),
        desc="Solver comparison",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        records = {}
        for name, sampler in (("heun", heun), ("dpmpp", dpmpp)):
            records[name] = evaluate_generation(
                model,
                loader,
                sampler,
                output / name,
                evaluator,
                seed=SEED,
                num_preview=NUM_PREVIEW,
                progress=progress,
            )
        save_metric_comparison(
            records,
            output / "metrics.png",
            limits=evaluation_metric_limits(
                name for record in records.values() for name in record
            ),
        )


if __name__ == "__main__":
    main()
