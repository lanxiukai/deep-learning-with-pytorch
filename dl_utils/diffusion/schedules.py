"""Discrete Gaussian noise schedules and their closed-form coefficients.

Index t=0 is the first noising step. The clean endpoint has alpha_bar=1.
These functions contain no network calls or sampling loops.
"""

import torch
import torch.nn.functional as F


def linear_beta_schedule(num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
    """Generate the per-step noise variances beta_t."""
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer.")
    if not 0 < beta_start <= beta_end < 1:
        raise ValueError("Expected 0 < beta_start <= beta_end < 1.")
    return torch.linspace(beta_start, beta_end, num_steps)


def build_diffusion_coefficients(betas):
    """Compute q(x_t | x_clean) and q(x_{t-1} | x_t, x_clean) coefficients."""
    if (
        betas.ndim != 1
        or betas.numel() == 0
        or not torch.all((betas > 0) & (betas < 1))
    ):
        raise ValueError("betas must be a nonempty vector with values in (0, 1).")
    # alpha_t is one-step signal power; alpha_bar_t is its cumulative product.
    alphas = 1 - betas
    alpha_bars = alphas.cumprod(0)
    # A leading alpha_bar=1 represents the clean endpoint.
    alpha_bars_with_clean = F.pad(alpha_bars, (1, 0), value=1)
    previous_alpha_bars = alpha_bars_with_clean[:-1]
    return {
        "betas": betas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": alpha_bars.sqrt(),
        "sqrt_one_minus_alpha_bars": (1 - alpha_bars).sqrt(),
        "posterior_variance": betas * (1 - previous_alpha_bars) / (1 - alpha_bars),
        "posterior_mean_coef_x0": betas * previous_alpha_bars.sqrt() / (1 - alpha_bars),
        "posterior_mean_coef_xt": alphas.sqrt()
        * (1 - previous_alpha_bars)
        / (1 - alpha_bars),
        "alpha_bars_with_clean": alpha_bars_with_clean,
    }
