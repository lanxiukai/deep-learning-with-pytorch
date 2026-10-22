"""Epsilon-prediction DDPM and deterministic DDIM.

Index t=0 is the first noising step; t=-1 is the clean endpoint.
DDPM visits adjacent steps. DDIM may skip steps while keeping the same x0
and epsilon estimate for each reverse transition.
"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from dl_utils.diffusion.solvers import guided_prediction


def _extract(values, time, sample):
    """Select one coefficient per image and broadcast over its pixels."""
    return values[time].reshape(len(sample), *([1] * (sample.ndim - 1)))


class GaussianDiffusion(nn.Module):
    betas: torch.Tensor
    alpha_bars: torch.Tensor
    sqrt_alpha_bars: torch.Tensor
    sqrt_one_minus_alpha_bars: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_mean_coef_x0: torch.Tensor
    posterior_mean_coef_xt: torch.Tensor
    alpha_bars_with_clean: torch.Tensor

    def __init__(self, num_steps=1000):
        super().__init__()
        self.num_steps = num_steps
        betas = torch.linspace(1e-4, 0.02, num_steps)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(0)
        previous = F.pad(alpha_bars[:-1], (1, 0), value=1)
        buffers = {
            "betas": betas,
            "alpha_bars": alpha_bars,
            "sqrt_alpha_bars": alpha_bars.sqrt(),
            "sqrt_one_minus_alpha_bars": (1 - alpha_bars).sqrt(),
            "posterior_variance": betas * (1 - previous) / (1 - alpha_bars),
            "posterior_mean_coef_x0": betas * previous.sqrt() / (1 - alpha_bars),
            "posterior_mean_coef_xt": alphas.sqrt() * (1 - previous) / (1 - alpha_bars),
            "alpha_bars_with_clean": F.pad(alpha_bars, (1, 0), value=1),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def signal_scale(self, time, sample):
        return _extract(self.sqrt_alpha_bars, time, sample)

    def noise_scale(self, time, sample):
        return _extract(self.sqrt_one_minus_alpha_bars, time, sample)

    def q_sample(self, clean, time, noise):
        """q(x_t | x_0): directly add the appropriate amount of Gaussian noise."""
        return (
            self.signal_scale(time, clean) * clean
            + self.noise_scale(time, clean) * noise
        )

    def predict_start(self, noisy, time, epsilon, clip_x0=(-1, 1)):
        clean = (noisy - self.noise_scale(time, noisy) * epsilon) / self.signal_scale(
            time, noisy
        )
        return clean.clamp(*clip_x0) if clip_x0 is not None else clean

    def _guided_output(self, model, noisy, time, labels, guidance):
        return guided_prediction(model, noisy, time, labels, guidance)

    def model_predictions(
        self, model, noisy, time, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        epsilon = self._guided_output(model, noisy, time, labels, guidance)
        clean = self.predict_start(noisy, time, epsilon, clip_x0)
        if clip_x0 is not None:
            # Clipping x0 also changes the noise direction in the DDIM update.
            epsilon = (
                noisy - self.signal_scale(time, noisy) * clean
            ) / self.noise_scale(time, noisy)
        return epsilon, clean

    def q_posterior(self, clean, noisy, time):
        mean = (
            _extract(self.posterior_mean_coef_x0, time, noisy) * clean
            + _extract(self.posterior_mean_coef_xt, time, noisy) * noisy
        )
        return mean, _extract(self.posterior_variance, time, noisy)

    def ddpm_step(
        self, model, noisy, time, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        _, clean = self.model_predictions(model, noisy, time, labels, guidance, clip_x0)
        mean, variance = self.q_posterior(clean, noisy, time)
        active = (time > 0).reshape(len(noisy), *([1] * (noisy.ndim - 1)))
        return mean + active * variance.sqrt() * torch.randn_like(noisy)

    def ddim_step(
        self,
        model,
        noisy,
        time,
        previous_time,
        *,
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
    ):
        epsilon, clean = self.model_predictions(
            model, noisy, time, labels, guidance, clip_x0
        )
        alpha_bar = _extract(self.alpha_bars_with_clean, previous_time + 1, noisy)
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * epsilon

    def inference_timesteps(self, steps):
        return (
            torch.linspace(self.num_steps - 1, 0, steps, device=self.betas.device)
            .round()
            .long()
        )

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        *,
        steps=50,
        method="ddim",
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
    ):
        """Start from supplied Gaussian noise; return the generated tensor."""
        times = (
            list(range(self.num_steps - 1, -1, -1))
            if method == "ddpm"
            else self.inference_timesteps(steps).tolist()
        )
        state = noise
        for current, previous in itertools.pairwise([*times, -1]):
            time = torch.full(
                (len(state),), current, device=state.device, dtype=torch.long
            )
            if method == "ddpm":
                state = self.ddpm_step(
                    model,
                    state,
                    time,
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
            else:
                state = self.ddim_step(
                    model,
                    state,
                    time,
                    torch.full_like(time, previous),
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
        return state
