"""Learn epsilon prediction for DDPM with a fixed linear variance schedule."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/ddpm"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiffusionUNet(image_size=IMAGE_SIZE).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    diffusion = GaussianDiffusion(num_steps=1000).to(device)
    loader = make_loader(image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images = images.to(device)
            time = torch.randint(diffusion.num_steps, (len(images),), device=device)
            noise = torch.randn_like(images)
            noisy = diffusion.q_sample(images, time, noise)
            prediction = model(noisy, time)
            loss = F.mse_loss(prediction, noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        print(f"Epoch {epoch}: loss={total_loss / total_examples:.4f}")
        save_model(
            OUTPUT_DIR / "latest.pth",
            ema,
            "unet",
            task="ddpm",
            diffusion={"num_steps": diffusion.num_steps},
        )


if __name__ == "__main__":
    main()
