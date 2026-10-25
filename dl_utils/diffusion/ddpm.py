"""Epsilon-prediction DDPM and DDIM with optional sampling noise.

Index t=0 is the first noising step; t=-1 is the clean endpoint.
DDPM visits adjacent steps. DDIM may skip steps while keeping the same x0
and epsilon estimate for each reverse transition.
"""

import itertools
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

# Forward schedule and closed-form Gaussian coefficients.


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


# Classifier-free guidance shared with velocity prediction.


def guided_prediction(model, state, time_steps, labels, guidance):
    conditional = model(state, time_steps, labels)
    if labels is None or guidance == 1:
        return conditional
    unconditional = model(state, time_steps, None)
    return unconditional + guidance * (conditional - unconditional)


# Forward noising and DDPM/DDIM reverse updates.


class DiffusionLosses(NamedTuple):
    """Per-image losses; total includes the weighted variational term."""

    total: torch.Tensor
    epsilon_mse: torch.Tensor
    variational_loss: torch.Tensor


def _extract(values, time_steps, sample):
    """Select one coefficient per image and broadcast over its pixels."""
    return values[time_steps].reshape(len(sample), *([1] * (sample.ndim - 1)))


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
        self.num_steps = num_steps
        betas = linear_beta_schedule(
            num_steps, beta_start=beta_start, beta_end=beta_end
        )
        buffers = build_diffusion_coefficients(betas)
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def _scales(self, time_steps, sample):
        """Broadcast sqrt(alpha_bar_t) and sqrt(1-alpha_bar_t) to each sample."""
        signal = _extract(self.sqrt_alpha_bars, time_steps, sample)
        sigma = _extract(self.sqrt_one_minus_alpha_bars, time_steps, sample)
        return signal, sigma

    def q_sample(self, clean, time_steps, noise):
        """q(x_t | x_0): scale the clean image and add Gaussian noise."""
        signal, sigma = self._scales(time_steps, clean)
        return signal * clean + sigma * noise

    def predict_start(self, noisy, time_steps, epsilon, clip_x0=(-1, 1)):
        signal, sigma = self._scales(time_steps, noisy)
        clean = (noisy - sigma * epsilon) / signal
        return clean.clamp(*clip_x0) if clip_x0 is not None else clean

    def _guided_output(self, model, noisy, time_steps, labels, guidance):
        """Predict epsilon; DiT overrides this to separate its variance head."""
        return guided_prediction(model, noisy, time_steps, labels, guidance)

    def q_posterior(self, clean, noisy, time_steps):
        mean = (
            _extract(self.posterior_mean_coef_x0, time_steps, noisy) * clean
            + _extract(self.posterior_mean_coef_xt, time_steps, noisy) * noisy
        )
        return mean, _extract(self.posterior_variance, time_steps, noisy)

    def p_mean_variance(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Reverse Gaussian parameters; the learned-variance subclass overrides this."""
        epsilon = self._guided_output(model, noisy, time_steps, labels, guidance)
        clean = self.predict_start(noisy, time_steps, epsilon, clip_x0)
        return self.q_posterior(clean, noisy, time_steps)

    def ddpm_step(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Sample one reverse Gaussian step; t=0 adds no noise.

        Pixel-space callers clip to [-1, 1]; latent-space callers pass None.
        """
        mean, variance = self.p_mean_variance(
            model, noisy, time_steps, labels=labels, guidance=guidance, clip_x0=clip_x0
        )
        active = (time_steps > 0).reshape(len(noisy), *([1] * (noisy.ndim - 1)))
        return mean + active * variance.sqrt() * torch.randn_like(noisy)

    def ddim_step(
        self,
        model,
        noisy,
        time_steps,
        previous_time_steps,
        *,
        eta=0.0,
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
    ):
        """Take a DDIM step; eta in [0, 1] controls fresh noise (0 disables it)."""
        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1.")
        epsilon = self._guided_output(model, noisy, time_steps, labels, guidance)
        signal, sigma = self._scales(time_steps, noisy)
        clean = (noisy - sigma * epsilon) / signal
        if clip_x0 is not None:
            clean = clean.clamp(*clip_x0)
            # Keep the DDIM noise direction consistent with the clipped image.
            epsilon = (noisy - signal * clean) / sigma
        # previous_time_steps=-1 selects alpha_bar=1, the exact clean endpoint.
        previous_alpha_bar = _extract(
            self.alpha_bars_with_clean, previous_time_steps + 1, noisy
        )
        if eta == 0:
            return (
                previous_alpha_bar.sqrt() * clean
                + (1 - previous_alpha_bar).sqrt() * epsilon
            )
        alpha_bar = _extract(self.alpha_bars, time_steps, noisy)
        variance = (
            eta**2
            * (1 - previous_alpha_bar)
            / (1 - alpha_bar)
            * (1 - alpha_bar / previous_alpha_bar)
        )
        direction_scale = (1 - previous_alpha_bar - variance).clamp_min(0).sqrt()
        state = previous_alpha_bar.sqrt() * clean + direction_scale * epsilon
        # The clean endpoint has zero variance, regardless of eta.
        if torch.any(variance > 0):
            state = state + variance.sqrt() * torch.randn_like(noisy)
        return state

    def inference_timesteps(self, steps):
        if (
            not isinstance(steps, int)
            or isinstance(steps, bool)
            or not 1 <= steps <= self.num_steps
        ):
            raise ValueError(
                "Sampling steps must be an integer between 1 and num_steps."
            )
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
        eta=0.0,
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
    ):
        """Start from supplied Gaussian noise; eta controls DDIM noise only."""
        if method not in ("ddpm", "ddim"):
            raise ValueError("Sampling method must be ddpm or ddim.")
        sampling_time_steps = (
            range(self.num_steps - 1, -1, -1)
            if method == "ddpm"
            else self.inference_timesteps(steps).tolist()
        )
        state = noise
        for current_time_step, previous_time_step in itertools.pairwise(
            [*sampling_time_steps, -1]
        ):
            time_steps = torch.full(
                (len(state),), current_time_step, device=state.device, dtype=torch.long
            )
            if method == "ddpm":
                state = self.ddpm_step(
                    model,
                    state,
                    time_steps,
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
            else:
                previous_time_steps = torch.full_like(time_steps, previous_time_step)
                state = self.ddim_step(
                    model,
                    state,
                    time_steps,
                    previous_time_steps,
                    eta=eta,
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
        return state


class LearnedVarianceDiffusion(GaussianDiffusion):
    """DiT learned-range variance with a continuous-latent Gaussian endpoint.

    Sampling shares the base-class clipping policy: pass clip_x0=None for latents.
    Only epsilon is guided; the variance head stays conditional.
    """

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
        minimum = _extract(self.min_log_variance, time_steps, sample)
        maximum = _extract(self.max_log_variance, time_steps, sample)
        return minimum + (variance_head + 1) / 2 * (maximum - minimum)

    def _predict_heads(self, model, x, time_steps, labels, guidance):
        epsilon, variance_head = model(x, time_steps, labels).chunk(2, 1)
        if labels is not None and guidance != 1:
            unconditional = model(x, time_steps, None).chunk(2, 1)[0]
            epsilon = unconditional + guidance * (epsilon - unconditional)
        return epsilon, variance_head

    def _guided_output(self, model, noisy, time_steps, labels, guidance):
        return self._predict_heads(model, noisy, time_steps, labels, guidance)[0]

    def training_losses(
        self, model, x0, time_steps, noise, labels=None, *, variance_weight=0.001
    ):
        noisy = self.q_sample(x0, time_steps, noise)
        epsilon, head = model(noisy, time_steps, labels).float().chunk(2, 1)
        epsilon_mse = (epsilon - noise).square().flatten(1).mean(1)
        # Train the variance head through the variational term, stopping epsilon.
        clean = self.predict_start(noisy, time_steps, epsilon.detach(), clip_x0=None)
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

    def p_mean_variance(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        epsilon, variance_head = self._predict_heads(
            model, noisy, time_steps, labels, guidance
        )
        clean = self.predict_start(noisy, time_steps, epsilon, clip_x0=clip_x0)
        mean = self.q_posterior(clean, noisy, time_steps)[0]
        variance = self.log_variance(variance_head, time_steps, noisy).exp()
        return mean, variance
