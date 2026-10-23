"""Epsilon-prediction DDPM and deterministic DDIM.

Index t=0 is the first noising step; t=-1 is the clean endpoint.
DDPM visits adjacent steps. DDIM may skip steps while keeping the same x0
and epsilon estimate for each reverse transition.
"""

import itertools
import math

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

    def __init__(self, num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        if not 0 < beta_start <= beta_end < 1:
            raise ValueError("Expected 0 < beta_start <= beta_end < 1.")
        self.num_steps = num_steps
        betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(0)
        # A leading alpha_bar=1 represents the clean endpoint.
        alpha_bars_with_clean = F.pad(alpha_bars, (1, 0), value=1)
        previous = alpha_bars_with_clean[:-1]
        buffers = {
            "betas": betas,
            "alpha_bars": alpha_bars,
            "sqrt_alpha_bars": alpha_bars.sqrt(),
            "sqrt_one_minus_alpha_bars": (1 - alpha_bars).sqrt(),
            "posterior_variance": betas * (1 - previous) / (1 - alpha_bars),
            "posterior_mean_coef_x0": betas * previous.sqrt() / (1 - alpha_bars),
            "posterior_mean_coef_xt": alphas.sqrt() * (1 - previous) / (1 - alpha_bars),
            "alpha_bars_with_clean": alpha_bars_with_clean,
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def _scales(self, time, sample):
        """Broadcast sqrt(alpha_bar_t) and sqrt(1-alpha_bar_t) to each sample."""
        signal = _extract(self.sqrt_alpha_bars, time, sample)
        sigma = _extract(self.sqrt_one_minus_alpha_bars, time, sample)
        return signal, sigma

    def q_sample(self, clean, time, noise):
        """q(x_t | x_0): scale the clean image and add Gaussian noise."""
        signal, sigma = self._scales(time, clean)
        return signal * clean + sigma * noise

    def predict_start(self, noisy, time, epsilon, clip_x0=(-1, 1)):
        signal, sigma = self._scales(time, noisy)
        clean = (noisy - sigma * epsilon) / signal
        return clean.clamp(*clip_x0) if clip_x0 is not None else clean

    def _guided_output(self, model, noisy, time, labels, guidance):
        """Predict epsilon; DiT overrides this to separate its variance head."""
        return guided_prediction(model, noisy, time, labels, guidance)

    def q_posterior(self, clean, noisy, time):
        mean = (
            _extract(self.posterior_mean_coef_x0, time, noisy) * clean
            + _extract(self.posterior_mean_coef_xt, time, noisy) * noisy
        )
        return mean, _extract(self.posterior_variance, time, noisy)

    def ddpm_step(
        self, model, noisy, time, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Sample the adjacent reverse step; time=0 adds no noise."""
        epsilon = self._guided_output(model, noisy, time, labels, guidance)
        clean = self.predict_start(noisy, time, epsilon, clip_x0)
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
        """Take a deterministic DDIM step, possibly skipping timesteps."""
        epsilon = self._guided_output(model, noisy, time, labels, guidance)
        signal, sigma = self._scales(time, noisy)
        clean = (noisy - sigma * epsilon) / signal
        if clip_x0 is not None:
            clean = clean.clamp(*clip_x0)
            # Keep the DDIM noise direction consistent with the clipped image.
            epsilon = (noisy - signal * clean) / sigma
        # previous_time=-1 selects alpha_bar=1, the exact clean endpoint.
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
            range(self.num_steps - 1, -1, -1)
            if method == "ddpm"
            else self.inference_timesteps(steps).tolist()
        )
        state = noise
        for current, previous in itertools.pairwise([*times, -1]):
            t = torch.full(
                (len(state),), current, device=state.device, dtype=torch.long
            )
            if method == "ddpm":
                state = self.ddpm_step(
                    model, state, t, labels=labels, guidance=guidance, clip_x0=clip_x0
                )
            else:
                previous_t = torch.full_like(t, previous)
                state = self.ddim_step(
                    model,
                    state,
                    t,
                    previous_t,
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
        return state


class LearnedVarianceDiffusion(GaussianDiffusion):
    """DiT learned-range variance with a continuous-latent Gaussian endpoint."""

    def log_variance(self, head, time, sample):
        lower = self.posterior_variance.clone()
        lower[0] = lower[1]
        minimum = _extract(lower.log(), time, sample)
        maximum = _extract(self.betas.log(), time, sample)
        return minimum + (head + 1) / 2 * (maximum - minimum)

    def _heads(self, model, x, t, labels, guidance):
        epsilon, variance = model(x, t, labels).chunk(2, 1)
        if labels is not None and guidance != 1:
            unconditional = model(x, t, None).chunk(2, 1)[0]
            epsilon = unconditional + guidance * (epsilon - unconditional)
        return epsilon, variance

    def _guided_output(self, model, noisy, time, labels, guidance):
        return self._heads(model, noisy, time, labels, guidance)[0]

    def training_losses(
        self, model, x0, time, noise, labels=None, *, variance_weight=0.001
    ):
        noisy = self.q_sample(x0, time, noise)
        epsilon, head = model(noisy, time, labels).float().chunk(2, 1)
        simple = (epsilon - noise).square().flatten(1).mean(1)
        clean = self.predict_start(noisy, time, epsilon.detach(), clip_x0=None)
        mean = self.q_posterior(clean, noisy, time)[0]
        true_mean = self.q_posterior(x0, noisy, time)[0]
        logvar = self.log_variance(head, time, noisy)
        true_logvar = self.log_variance(-torch.ones_like(head), time, noisy)
        kl = 0.5 * (
            logvar
            - true_logvar
            - 1
            + (true_logvar - logvar).exp()
            + (true_mean - mean).square() * (-logvar).exp()
        )
        nll = 0.5 * (
            math.log(2 * math.pi) + logvar + (x0 - mean).square() * (-logvar).exp()
        )
        vb = (
            torch.where(time == 0, nll.flatten(1).mean(1), kl.flatten(1).mean(1))
            * self.num_steps
        )
        return simple + variance_weight * vb, simple, vb

    def ddpm_step(
        self,
        model,
        noisy,
        time,
        *,
        labels=None,
        guidance=1.0,
        clip_x0=None,
    ):
        epsilon, head = self._heads(model, noisy, time, labels, guidance)
        clean = self.predict_start(noisy, time, epsilon, clip_x0=clip_x0)
        mean = self.q_posterior(clean, noisy, time)[0]
        active = (time > 0)[:, None, None, None]
        return mean + active * (
            0.5 * self.log_variance(head, time, noisy)
        ).exp() * torch.randn_like(noisy)
