"""Train CDM with spatial observations, condition noise and class labels."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import low_resolution, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.sr3 import SR3, augment_condition
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
OUTPUT_DIR = infer_project_root() / "output/diffusion/sr3_cdm"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SR3(augmentation=True, class_conditional=True).to(device)
    diffusion = GaussianDiffusion().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    loader = make_loader(batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)
            low = low_resolution(images)
            index = torch.randint(diffusion.num_steps, (len(images),), device=device)
            low_power = diffusion.alpha_bars[index]
            high_power = diffusion.alpha_bars_with_clean[index]
            # Sample cumulative power inside an interval, not sqrt(power).
            power = low_power + torch.rand_like(low_power) * (high_power - low_power)
            noise = torch.randn_like(images)
            noisy = (
                power.sqrt()[:, None, None, None] * images
                + (1 - power).sqrt()[:, None, None, None] * noise
            )
            level = 0.3 * torch.rand_like(power)
            observation = augment_condition(low, level)
            prediction = model(noisy, power, observation, labels, level)
            loss = F.l1_loss(prediction, noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * len(images)
            total_examples += len(images)
        print(f"Epoch {epoch}: loss={total_loss / total_examples:.4f}")
        save_model(
            OUTPUT_DIR / "latest.pth", ema, "sr3", diffusion_steps=diffusion.num_steps
        )


if __name__ == "__main__":
    main()
