"""Closed-form Gaussian posterior moments and the DiT learned-variance loss."""

import math
from typing import NamedTuple

import torch

from dl_utils.diffusion.ddim import DiffusionSchedule, extract_coefficient


class PosteriorSchedule(DiffusionSchedule):
    """Extend the forward schedule with the exact moments of q(x_{t-1} | x_t, x_clean)."""

    # One posterior variance and two mean weights per step, each shaped (T,).
    posterior_variance: torch.Tensor
    posterior_mean_coef_x0: torch.Tensor
    posterior_mean_coef_xt: torch.Tensor

    @staticmethod
    def coefficients(betas):
        buffers = DiffusionSchedule.coefficients(betas)
        alpha_bars = buffers["alpha_bars"]
        # Align alpha_bar at t - 1 with alpha_bar at t. The prepended 1 is the
        # clean endpoint used as the previous value for the first noising step.
        previous = buffers["alpha_bars_with_clean"][:-1]
        # Keep the base schedule and add the variance and the weights on
        # x_clean and x_t in the posterior mean.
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
        # clean and noisy are (B, C, H, W). For time_steps (B,), the mean
        # weights are (B, 1, 1, 1) and broadcast across channels and space.
        mean = (
            extract_coefficient(self.posterior_mean_coef_x0, time_steps, noisy) * clean
            + extract_coefficient(self.posterior_mean_coef_xt, time_steps, noisy)
            * noisy
        )
        # Return the mean (B, C, H, W) and broadcastable variance (B, 1, 1, 1).
        return mean, extract_coefficient(self.posterior_variance, time_steps, noisy)


class DiffusionLosses(NamedTuple):
    """Per-image losses including the weighted sum used for training."""

    # Each field is (B,). total is epsilon_mse + variance_weight * variational_loss.
    total: torch.Tensor
    epsilon_mse: torch.Tensor
    variational_loss: torch.Tensor


class LearnedVarianceDiffusion(PosteriorSchedule):
    """Train DiT's noise and learned-range variance heads on continuous latents."""

    def __init__(self, num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
        super().__init__(num_steps, beta_start=beta_start, beta_end=beta_end)
        # At t = 0 the previous state is clean and the posterior variance is
        # zero. Use the next step in this copy to get a finite log reference.
        lower = self.posterior_variance.clone()
        lower[0] = lower[1]
        # Store the posterior lower reference and forward beta_t upper reference.
        self.register_buffer("min_log_variance", lower.log())
        self.register_buffer("max_log_variance", self.betas.log())

    def log_variance(self, variance_head, time_steps, sample):
        # The two (B, 1, 1, 1) references broadcast over the (B, C, H, W) head.
        minimum = extract_coefficient(self.min_log_variance, time_steps, sample)
        maximum = extract_coefficient(self.max_log_variance, time_steps, sample)
        # Map head values in [-1, 1] to interpolation weights in [0, 1].
        # Values outside [-1, 1] extrapolate in log-variance space.
        return minimum + (variance_head + 1) / 2 * (maximum - minimum)

    def training_losses(
        self, model, z_0, time_steps, noise, labels=None, *, variance_weight=0.001
    ):
        """Fit epsilon with MSE and the variance head with the variational term."""
        # Add noise to clean latents z_0 (B, C, H, W) at time_steps (B,).
        noisy = self.q_sample(z_0, time_steps, noise)
        # Split the (B, 2 * C, H, W) prediction into two (B, C, H, W) heads.
        epsilon, head = model(noisy, time_steps, labels).float().chunk(2, 1)
        # Average over latent coordinates to keep one noise loss per sample (B,).
        epsilon_mse = (epsilon - noise).square().flatten(1).mean(1)
        # Use the noise estimate to form the reverse mean. Detach epsilon so
        # the variational term backpropagates through the variance head.
        clean = self.estimate_clean(noisy, time_steps, epsilon.detach(), clip_x0=None)
        # Use the same posterior coefficients with the estimate and the true z_0.
        mean = self.q_posterior(clean, noisy, time_steps)[0]
        true_mean = self.q_posterior(z_0, noisy, time_steps)[0]
        # The (B, 1, 1, 1) true log-variance broadcasts over the model's
        # per-coordinate log-variance (B, C, H, W).
        logvar = self.log_variance(head, time_steps, noisy)
        true_logvar = extract_coefficient(self.min_log_variance, time_steps, noisy)
        # Per-coordinate Gaussian KL(q || p_theta) used at t > 0.
        kl = 0.5 * (
            logvar
            - true_logvar
            - 1
            + (true_logvar - logvar).exp()
            + (true_mean - mean).square() * (-logvar).exp()
        )
        # At t = 0 the reverse mean is the clean estimate. Use the Gaussian
        # negative log-likelihood of the true clean latent for this step.
        nll = 0.5 * (
            math.log(2 * math.pi) + logvar + (z_0 - clean).square() * (-logvar).exp()
        )
        # Average over latent coordinates, then select one term per sample.
        # Multiplying by T estimates a sum over time with uniformly sampled steps.
        variational_loss = (
            torch.where(time_steps == 0, nll.flatten(1).mean(1), kl.flatten(1).mean(1))
            * self.num_steps
        )
        return DiffusionLosses(
            epsilon_mse + variance_weight * variational_loss,
            epsilon_mse,
            variational_loss,
        )
