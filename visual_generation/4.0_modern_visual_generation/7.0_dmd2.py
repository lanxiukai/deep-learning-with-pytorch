"""DMD2: five online fake-score/GAN updates per stopped score-difference student update."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model, save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.distillation import (
    FakeScoreCritic,
    dm_surrogate,
    student_rollout,
)
from dl_utils.diffusion.edm import edm_noise_grid
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.ema import update_ema

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
STUDENT_STEPS = 1
TEACHER_CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dmd2"


def main():
    torch.manual_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, _ = load_model(TEACHER_CHECKPOINT, device)
    model = copy.deepcopy(teacher).train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    critic = FakeScoreCritic(teacher).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    optimizer_aux = torch.optim.AdamW(
        critic.parameters(), lr=LEARNING_RATE, weight_decay=0
    )
    sigmas = edm_noise_grid(STUDENT_STEPS + 1, device)[:-2]
    loader = make_loader(batch_size=BATCH_SIZE)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for real, labels in tqdm(loader, desc=f"Epoch {epoch}"):
            real, labels = real.to(device), labels.to(device)
            batch = len(real)
            for _ in range(5):
                with torch.no_grad():
                    stage = torch.randint(len(sigmas), ()).item()
                    fake = student_rollout(
                        model, torch.randn_like(real), labels, sigmas, stop_at=stage
                    )
                sigma = (
                    (-1.2 + 1.2 * torch.randn(batch, device=device))
                    .exp()
                    .clamp(0.002, 80)
                )
                s = sigma[:, None, None, None]
                noisy_fake = fake + s * torch.randn_like(real)
                noisy_real = real + s * torch.randn_like(real)
                critic.requires_grad_(True)
                fake_prediction, fake_logits = critic(noisy_fake, sigma, labels)
                _, real_logits = critic(noisy_real, sigma, labels)
                weight = (sigma.square() + teacher.sigma_data**2) / (
                    sigma * teacher.sigma_data
                ).square()
                score_loss = (
                    weight * (fake_prediction - fake).square().flatten(1).mean(1)
                ).mean()
                discriminator_loss = (
                    F.softplus(fake_logits).mean() + F.softplus(-real_logits).mean()
                )
                optimizer_aux.zero_grad(set_to_none=True)
                (score_loss + 0.01 * discriminator_loss).backward()
                optimizer_aux.step()

            # Freeze critic weights, while preserving the GAN derivative to its input.
            critic.requires_grad_(False)
            stage = torch.randint(len(sigmas), ()).item()
            generated = student_rollout(
                model,
                torch.randn_like(real),
                labels,
                sigmas,
                stop_at=stage,
                track_last=True,
            )
            sigma = (
                (-1.2 + 1.2 * torch.randn(batch, device=device)).exp().clamp(0.002, 80)
            )
            noisy = generated + sigma[:, None, None, None] * torch.randn_like(real)
            with torch.no_grad():
                real_denoised = teacher(noisy.detach(), sigma, labels)
                fake_denoised = critic.denoiser(noisy.detach(), sigma, labels)
            dm, _ = dm_surrogate(generated, real_denoised, fake_denoised)
            _, logits = critic(noisy, sigma, labels)
            loss = dm.mean() + 0.01 * F.softplus(-logits).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(ema, model, 0.999)
            total_loss += loss.item() * batch
            total_examples += batch
        print(f"Epoch {epoch}: surrogate={total_loss / total_examples:.4f}")
        save_model(
            OUTPUT_DIR / "latest.pth", ema, "edm", student_sigmas=sigmas.tolist()
        )


if __name__ == "__main__":
    main()
