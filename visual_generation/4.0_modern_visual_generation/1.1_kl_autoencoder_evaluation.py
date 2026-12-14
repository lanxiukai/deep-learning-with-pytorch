"""Compare held-out originals, posterior-mean reconstructions and posterior samples.

The default EMA codec has 3.617 M parameters. It maps 128x128 RGB images to a
four-channel latent grid at one eighth the input height and width.

The script previews SAMPLES images from the 1,432-image AFHQv2 validation split,
saves reconstructions.png, and reports the posterior-mean reconstruction L1.
"""

import torch

from dl_utils.diffusion.checkpoints import load_model
from dl_utils.diffusion.data import evaluation_data_root, make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu

CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
DATA_DIR = None  # Defaults to the training dataset.
SAMPLES = 6
SEED = 123


@torch.no_grad()
def main():
    device = try_gpu()
    model, state = load_model(CHECKPOINT, device)
    loader = make_loader(
        root=evaluation_data_root(state, DATA_DIR),
        split="validation",
        limit=SAMPLES,
        batch_size=SAMPLES,
        num_workers=0,
    )
    images, _ = next(iter(loader))
    images = images.to(device)
    torch.manual_seed(SEED)
    sampled, mu, _, _ = model(images)
    mean = model.decoder(mu)
    save_image_row_grid(
        [images, mean, sampled],
        ["Original", "Posterior mean", "Posterior sample"],
        CHECKPOINT.parent / "reconstructions.png",
        dpi=120,
    )
    print(
        f"Posterior-mean L1 on {len(images)} validation images: {(mean - images).abs().mean().item():.4f}"
    )


if __name__ == "__main__":
    main()
