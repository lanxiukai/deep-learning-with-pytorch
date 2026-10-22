"""Train DiT epsilon prediction and learned-range variance in the frozen latent space."""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.modern.checkpoints import load_codec, save_model
from dl_utils.modern.learned_variance import LearnedVarianceDiffusion
from dl_utils.modern.transformer import DiffusionTransformer
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dit"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = DiffusionTransformer(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=2 * codec.latent_channels,
    ).to(device)
    diffusion = LearnedVarianceDiffusion().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    loader = make_loader(batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                clean = codec.encode_latent(images, latent_scale=scale)
            labels = torch.where(
                torch.rand(len(labels), device=device) < 0.1, NUM_CLASSES, labels
            )
            time = torch.randint(diffusion.num_steps, (len(clean),), device=device)
            per_image, _, _ = diffusion.training_losses(
                model, clean, time, torch.randn_like(clean), labels
            )
            loss = per_image.mean()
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
            "dit",
            latent_scale=scale,
            diffusion_steps=diffusion.num_steps,
        )


if __name__ == "__main__":
    main()
