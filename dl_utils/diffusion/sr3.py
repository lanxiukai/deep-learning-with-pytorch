"""SR3 continuous power conditioning and the later CDM augmentation increment."""

import torch
from torch import nn

from dl_utils.diffusion.data import NUM_CLASSES, upsample
from dl_utils.diffusion.unet import TimeConditionedUNet


class SR3(nn.Module):
    def __init__(
        self,
        image_size=128,
        hidden_dims=(64, 128, 256, 384),
        augmentation=False,
        class_conditional=False,
    ):
        super().__init__()
        self._config = {
            "image_size": image_size,
            "hidden_dims": list(hidden_dims),
            "augmentation": augmentation,
            "class_conditional": class_conditional,
        }
        self.augmentation, self.class_conditional = augmentation, class_conditional
        self.network = TimeConditionedUNet(
            image_size=image_size,
            in_channels=6,
            out_channels=3,
            hidden_dims=hidden_dims,
            residual_resampling=True,
            residual_scale=2**-0.5,
            num_classes=NUM_CLASSES if class_conditional else None,
            extra_noise_condition=augmentation,
        )

    def config(self):
        return self._config

    def forward(self, noisy, power, low, labels=None, augmentation_level=None):
        extra_time = None
        if self.augmentation:
            if augmentation_level is None:
                raise ValueError(
                    "augmentation_level is required for condition augmentation."
                )
            extra_time = augmentation_level * 1000
        observation = upsample(low, noisy.shape[-2:])
        return self.network(
            torch.cat((noisy, observation), 1),
            power * 1000,
            labels if self.class_conditional else None,
            extra_time=extra_time,
        )


def augment_condition(low, strength):
    if strength.shape != (len(low),) or not torch.all((strength >= 0) & (strength < 1)):
        raise ValueError(
            "Condition noise strengths must have shape [B] and lie in [0, 1)."
        )
    s = strength[:, None, None, None]
    return (1 - s.square()).sqrt() * low + s * torch.randn_like(low)


def spatial_condition(low, mode="aligned"):
    """Keep, remove or mismatch observations for retrained ablations/diagnostics.

    A nonzero cyclic shift mismatches every example, including two-item batches.
    Apply this once per batch/trajectory, never independently at every noise step.
    """
    if mode == "aligned":
        return low
    if mode == "removed":
        return torch.zeros_like(low)
    if mode == "shuffled":
        if len(low) < 2:
            raise ValueError(
                "Shuffled observations require at least two examples per batch."
            )
        shift = torch.randint(1, len(low), (), device=low.device).item()
        return low.roll(shift, dims=0)
    raise ValueError("Condition mode must be aligned, shuffled or removed.")


def validate_cascade_conditioner(low_model, low_state, high_state):
    """Require a matching RGB DDPM and the same prepared dataset/split protocol."""
    if low_state["kind"] != "unet" or low_model.in_channels != 3:
        raise ValueError("The cascade conditioner must be a pixel RGB DDPM U-Net.")
    if low_model.sample_size * 2 != high_state["model_config"]["image_size"]:
        raise ValueError(
            "The low generator size must match the recorded 2x SR degradation."
        )
    if low_state["algorithm"]["task"] != "ddpm":
        raise ValueError("The low generator must use the DDPM sampling recipe.")
    low_data, high_data = (
        low_state["data_config"],
        high_state["data_config"],
    )
    for name in (
        "dataset",
        "classes",
        "split_seed",
        "split_policy",
        "range",
        "split_sizes",
    ):
        if low_data[name] != high_data[name]:
            raise ValueError(f"Cascade dataset protocol mismatch: {name}.")
    low_pre, high_pre = low_data["preprocessing"], high_data["preprocessing"]
    for name in ("cache", "input_64px"):
        if low_pre[name] != high_pre[name]:
            raise ValueError(f"Cascade preprocessing mismatch: {name}.")


@torch.no_grad()
def sample_sr3(
    model,
    diffusion,
    noise,
    low,
    labels=None,
    *,
    steps=50,
    augmentation_level=0.0,
    condition_mode="aligned",
):
    state = noise.clone()
    if not 0 <= augmentation_level < 1:
        raise ValueError("augmentation_level must lie in [0, 1).")
    if not model.augmentation and augmentation_level != 0:
        raise ValueError("A model without condition augmentation requires level zero.")
    low = spatial_condition(low, condition_mode)
    level = torch.full((len(low),), augmentation_level, device=low.device)
    if model.augmentation:
        low = augment_condition(low, level)
    indices = diffusion.inference_timesteps(steps)
    powers = torch.cat(
        (diffusion.alpha_bars[indices], torch.ones(1, device=noise.device))
    )
    for i in range(steps):
        power, next_power = powers[i], powers[i + 1]
        epsilon = model(state, power.expand(len(noise)), low, labels, level)
        alpha = power / next_power
        beta = 1 - alpha
        mean = (state - beta / (1 - power).sqrt() * epsilon) / alpha.sqrt()
        state = mean + beta.sqrt() * torch.randn_like(state) if i + 1 < steps else mean
    return state
