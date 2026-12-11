"""Closed-form Gaussian posterior moments and the DiT learned-variance loss."""

import math
from typing import NamedTuple

import torch

from dl_utils.diffusion.ddim import DiffusionSchedule, extract_coefficient


class PosteriorSchedule(DiffusionSchedule):
    """Extend the forward schedule with the exact moments of q(x_{t-1} | x_t, x_clean)."""

    posterior_variance: torch.Tensor
    posterior_mean_coef_x0: torch.Tensor
    posterior_mean_coef_xt: torch.Tensor

    @staticmethod
    def coefficients(betas):
        buffers = DiffusionSchedule.coefficients(betas)
        alpha_bars = buffers["alpha_bars"]
        previous = buffers["alpha_bars_with_clean"][:-1]
        return {
            **buffers,
            "posterior_variance": betas * (1 - previous) / (1 - alpha_bars),
            "posterior_mean_coef_x0": betas * previous.sqrt() / (1 - alpha_bars),
            "posterior_mean_coef_xt": (1 - betas).sqrt()
            * (1 - previous)
            / (1 - alpha_bars),
        }

    def q_posterior(self, clean, noisy, time_steps):
        """Return the mean and variance of q(x_{t-1} | x_t, x_clean)."""
        mean = (
            extract_coefficient(self.posterior_mean_coef_x0, time_steps, noisy) * clean
            + extract_coefficient(self.posterior_mean_coef_xt, time_steps, noisy)
            * noisy
        )
        return mean, extract_coefficient(self.posterior_variance, time_steps, noisy)


class DiffusionLosses(NamedTuple):
    """Per-image losses including the weighted sum used for training."""

    total: torch.Tensor
    epsilon_mse: torch.Tensor
    variational_loss: torch.Tensor


class LearnedVarianceDiffusion(PosteriorSchedule):
    """Train DiT's noise and learned-range variance heads on continuous latents."""

    def __init__(self, num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
        super().__init__(num_steps, beta_start=beta_start, beta_end=beta_end)
        if num_steps < 2:
            raise ValueError("Learned variance requires at least two diffusion steps.")
        # At the clean endpoint the exact posterior variance is zero. Use the
        # next posterior variance as the finite lower log-variance bound.
        lower = self.posterior_variance.clone()
        lower[0] = lower[1]
        self.register_buffer("min_log_variance", lower.log())
        self.register_buffer("max_log_variance", self.betas.log())

    def log_variance(self, variance_head, time_steps, sample):
        minimum = extract_coefficient(self.min_log_variance, time_steps, sample)
        maximum = extract_coefficient(self.max_log_variance, time_steps, sample)
        return minimum + (variance_head + 1) / 2 * (maximum - minimum)

    def training_losses(
        self, model, x0, time_steps, noise, labels=None, *, variance_weight=0.001
    ):
        """Fit epsilon with MSE and the variance head with the variational term."""
        noisy = self.q_sample(x0, time_steps, noise)
        epsilon, head = model(noisy, time_steps, labels).float().chunk(2, 1)
        epsilon_mse = (epsilon - noise).square().flatten(1).mean(1)
        # Train the variance head through the variational term, stopping epsilon.
        clean = self.estimate_clean(noisy, time_steps, epsilon.detach(), clip_x0=None)
        mean = self.q_posterior(clean, noisy, time_steps)[0]
        true_mean = self.q_posterior(x0, noisy, time_steps)[0]
        logvar = self.log_variance(head, time_steps, noisy)
        true_logvar = self.log_variance(-torch.ones_like(head), time_steps, noisy)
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
        variational_loss = (
            torch.where(time_steps == 0, nll.flatten(1).mean(1), kl.flatten(1).mean(1))
            * self.num_steps
        )
        return DiffusionLosses(
            epsilon_mse + variance_weight * variational_loss,
            epsilon_mse,
            variational_loss,
        )
