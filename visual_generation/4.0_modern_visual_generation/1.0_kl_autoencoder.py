"""Train the f=8 KL codec with L1, LPIPS, KL and delayed PatchGAN losses."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.data import make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.modern.autoencoder_evaluation import latent_statistics
from dl_utils.modern.checkpoints import save_model
from dl_utils.modern.kl_autoencoder import (
    KLPerceptualAutoencoder,
    PatchDiscriminator,
    PerceptualLoss,
)
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
DISCRIMINATOR_START = 10000
OUTPUT_DIR = infer_project_root() / "output/diffusion/kl_autoencoder"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KLPerceptualAutoencoder().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    discriminator = PatchDiscriminator().to(device)
    perceptual = PerceptualLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.9))
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.9)
    )
    loader = make_loader(batch_size=BATCH_SIZE)
    step = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for images, _ in tqdm(loader, desc=f"Epoch {epoch}"):
            images = images.to(device)
            discriminator.requires_grad_(False)
            reconstruction, mu, logvar, _ = model(images)
            l1 = F.l1_loss(reconstruction, images)
            lpips = perceptual(reconstruction, images).mean()
            kl = (
                0.5 * (mu.square() + logvar.exp() - 1 - logvar).flatten(1).sum(1).mean()
            )
            adversarial = (
                -discriminator(reconstruction).mean()
                if step >= DISCRIMINATOR_START
                else images.new_zeros(())
            )
            loss = l1 + lpips + 1e-6 * kl + 0.1 * adversarial
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if step >= DISCRIMINATOR_START:
                discriminator.requires_grad_(True)
                real_logits = discriminator(images)
                fake_logits = discriminator(reconstruction.detach())
                d_loss = F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
                optimizer_d.zero_grad(set_to_none=True)
                d_loss.backward()
                optimizer_d.step()
            update_ema(ema, model, 0.999)
            step += 1
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        # Calibrate the exact EMA codec on unaugmented training images.
        calibration = make_loader(
            batch_size=BATCH_SIZE, augment=False, shuffle=False, limit=2020
        )
        statistics = latent_statistics(ema, calibration, device)
        print(
            f"Epoch {epoch}: loss={total_loss / total_examples:.4f}, latent_scale={statistics['latent_scale']:.4f}"
        )
        save_model(
            OUTPUT_DIR / "latest.pth",
            ema,
            "autoencoder",
            latent_scale=statistics["latent_scale"],
            latent_statistics=statistics,
        )


if __name__ == "__main__":
    main()
