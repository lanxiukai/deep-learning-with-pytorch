"""Train the deterministic bicubic-input super-resolution baseline."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import low_resolution, make_loader, upsample
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/sr_regression"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiffusionUNet().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    loader = make_loader(batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)
            low = low_resolution(images)
            prediction = model(
                upsample(low, images.shape[-2:]),
                torch.zeros(len(images), device=device),
            )
            loss = F.mse_loss(prediction, images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        print(f"Epoch {epoch}: loss={total_loss / total_examples:.4f}")
        save_model(OUTPUT_DIR / "latest.pth", ema, "unet")


if __name__ == "__main__":
    main()
