"""Forward Gaussian noising and DDIM sampling on a discrete time grid."""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from dl_utils.diffusion.guidance import guided_prediction


def linear_beta_schedule(num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
    """Generate the per-step noise variances beta_t."""
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer.")
    if not 0 < beta_start <= beta_end < 1:
        raise ValueError("Expected 0 < beta_start <= beta_end < 1.")
    return torch.linspace(beta_start, beta_end, num_steps)  # (T,), T = num_steps


def extract_coefficient(values, time_steps, sample):
    """Select one coefficient per image and broadcast over its pixels."""
    return values[time_steps].reshape(len(sample), *([1] * (sample.ndim - 1)))


class DiffusionSchedule(nn.Module):
    """Index 0 is the first noising step and -1 is the clean endpoint."""

    betas: torch.Tensor
    alpha_bars: torch.Tensor
    sqrt_alpha_bars: torch.Tensor
    sqrt_one_minus_alpha_bars: torch.Tensor
    alpha_bars_with_clean: torch.Tensor

    def __init__(self, num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.num_steps = num_steps
        betas = linear_beta_schedule(
            num_steps, beta_start=beta_start, beta_end=beta_end
        )
        for name, values in self.coefficients(betas).items():
            self.register_buffer(name, values)

    @staticmethod
    def coefficients(betas):
        if (
            betas.ndim != 1
            or betas.numel() == 0
            or not torch.all((betas > 0) & (betas < 1))
        ):
            raise ValueError("betas must be a nonempty vector with values in (0, 1).")
        alpha_bars = (1 - betas).cumprod(0)
        return {
            "betas": betas,
            "alpha_bars": alpha_bars,
            "sqrt_alpha_bars": alpha_bars.sqrt(),
            "sqrt_one_minus_alpha_bars": (1 - alpha_bars).sqrt(),
            "alpha_bars_with_clean": F.pad(alpha_bars, (1, 0), value=1),
        }

    def _scales(self, time_steps, sample):
        """Broadcast sqrt(alpha_bar_t) and sqrt(1-alpha_bar_t) to each sample."""
        signal = extract_coefficient(self.sqrt_alpha_bars, time_steps, sample)
        sigma = extract_coefficient(self.sqrt_one_minus_alpha_bars, time_steps, sample)
        return signal, sigma

    def q_sample(self, clean, time_steps, noise):
        """Draw from q(x_t | x_clean) using the supplied Gaussian noise."""
        signal, sigma = self._scales(time_steps, clean)
        return signal * clean + sigma * noise

    def estimate_clean(self, noisy, time_steps, epsilon, clip_x0=(-1, 1)):
        """Estimate the clean endpoint from x_t and the predicted epsilon."""
        signal, sigma = self._scales(time_steps, noisy)
        clean = (noisy - sigma * epsilon) / signal
        return clean.clamp(*clip_x0) if clip_x0 is not None else clean

    def _ddim_scales(self, time_steps, target_time_steps, sample, eta=0.0):
        """Return clean, retained-direction and fresh-noise scales for t -> s.

        time_steps indexes the current t and target_time_steps the destination s.
        The dictionary values have shape (B, 1, 1, 1) for image/latent samples.
        They correspond to a_s, r_(t->s) and sigma_(t->s), respectively.
        """
        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1.")

        # The destination may skip steps. Index -1 is the clean endpoint.
        target_alpha_bar = extract_coefficient(
            self.alpha_bars_with_clean, target_time_steps + 1, sample
        )
        clean_scale = target_alpha_bar.sqrt()
        direction_variance = 1 - target_alpha_bar
        noise_scale = torch.zeros_like(clean_scale)

        # Allocate part of the target variance to fresh noise when eta is positive.
        if eta > 0:
            alpha_bar = extract_coefficient(self.alpha_bars, time_steps, sample)
            variance = (
                eta**2
                * (1 - target_alpha_bar)
                / (1 - alpha_bar)
                * (1 - alpha_bar / target_alpha_bar)
            )
            direction_variance = (direction_variance - variance).clamp_min(0)
            noise_scale = variance.sqrt()

        return {
            "clean_scale": clean_scale,
            "direction_scale": direction_variance.sqrt(),
            "noise_scale": noise_scale,
        }

    def ddim_step(
        self,
        model,
        noisy,
        time_steps,
        target_time_steps,
        *,
        eta=0.0,
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
    ):
        """Take one DDIM step. Eta controls the amount of fresh noise."""
        scales = self._ddim_scales(time_steps, target_time_steps, noisy, eta)

        def predict_epsilon(state, time, condition):
            # Epsilon occupies the first C channels of both single- and dual-head models.
            return model(state, time, condition)[:, : state.shape[1]]

        epsilon = guided_prediction(
            predict_epsilon, noisy, time_steps, labels, guidance
        )
        clean = self.estimate_clean(noisy, time_steps, epsilon, clip_x0)
        if clip_x0 is not None:
            # Keep the DDIM noise direction consistent with the clipped image.
            signal, sigma = self._scales(time_steps, noisy)
            epsilon = (noisy - signal * clean) / sigma

        state = scales["clean_scale"] * clean + scales["direction_scale"] * epsilon

        # The clean endpoint and deterministic transitions consume no random draws.
        if eta > 0 and torch.any(scales["noise_scale"] > 0):
            state = state + scales["noise_scale"] * torch.randn_like(noisy)
        return state

    def inference_timesteps(self, steps):
        """Select a descending DDIM grid within the training noise schedule."""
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
        )  # (steps,)

    @torch.no_grad()
    def sample_ddim(
        self,
        model,
        noise,
        *,
        steps=50,
        eta=0.0,
        labels=None,
        guidance=1.0,
        clip_x0=(-1, 1),
        on_step=None,
    ):
        """Follow the selected DDIM grid from the initial noise to the clean endpoint."""
        grid = self.inference_timesteps(steps).tolist()
        state = noise
        if on_step is not None:
            on_step(grid[0], state)
        for current, target in itertools.pairwise([*grid, -1]):
            time = torch.full(
                (len(state),), current, device=state.device, dtype=torch.long
            )
            state = self.ddim_step(
                model,
                state,
                time,
                torch.full_like(time, target),
                eta=eta,
                labels=labels,
                guidance=guidance,
                clip_x0=clip_x0,
            )
            if on_step is not None:
                on_step(target, state)
        return state
