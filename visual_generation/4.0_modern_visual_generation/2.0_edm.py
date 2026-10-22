"""Train a class-conditional EDM denoiser with preconditioning and weighted MSE."""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.edm import EDMPreconditioner
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/edm"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EDMPreconditioner(DiffusionUNet(num_classes=NUM_CLASSES)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    loader = make_loader(batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)
            sigma = (-1.2 + 1.2 * torch.randn(len(images), device=device)).exp()
            noisy = images + sigma[:, None, None, None] * torch.randn_like(images)
            denoised = model(noisy, sigma, labels)
            weight = (sigma.square() + model.sigma_data**2) / (
                sigma * model.sigma_data
            ).square()
            loss = (weight * (denoised - images).square().flatten(1).mean(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        print(f"Epoch {epoch}: loss={total_loss / total_examples:.4f}")
        save_model(OUTPUT_DIR / "latest.pth", ema, "edm")


if __name__ == "__main__":
    main()
