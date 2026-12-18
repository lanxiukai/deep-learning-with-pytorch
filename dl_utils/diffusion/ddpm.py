"""Pixel-space Gaussian diffusion with adjacent reverse sampling or a DDIM grid."""

import torch

from dl_utils.diffusion.ddim import linear_beta_schedule
from dl_utils.diffusion.guidance import drop_class_labels, guided_prediction
from dl_utils.diffusion.posterior import PosteriorSchedule

__all__ = [
    "GaussianDiffusion",
    "build_diffusion_coefficients",
    "drop_class_labels",
    "guided_prediction",
    "linear_beta_schedule",
]


build_diffusion_coefficients = PosteriorSchedule.coefficients


class GaussianDiffusion(PosteriorSchedule):
    """Discrete diffusion process used by the pixel-space DDPM experiments."""

    def p_mean_variance(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        epsilon = guided_prediction(model, noisy, time_steps, labels, guidance)
        clean = self.estimate_clean(noisy, time_steps, epsilon, clip_x0)
        return self.q_posterior(clean, noisy, time_steps)

    def ddpm_step(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Sample the adjacent reverse transition, returning its mean at t=0."""
        mean, variance = self.p_mean_variance(
            model, noisy, time_steps, labels=labels, guidance=guidance, clip_x0=clip_x0
        )
        # At t=0, return the mean at the clean endpoint without added noise.
        active = (time_steps > 0).reshape(len(noisy), *([1] * (noisy.ndim - 1)))
        return mean + active * variance.sqrt() * torch.randn_like(noisy)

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
        on_step=None,
    ):
        """DDIM uses the selected grid. DDPM visits every adjacent training step."""
        if method == "ddim":
            return self.sample_ddim(
                model,
                noise,
                steps=steps,
                eta=eta,
                labels=labels,
                guidance=guidance,
                clip_x0=clip_x0,
                on_step=on_step,
            )
        if method != "ddpm":
            raise ValueError("Sampling method must be ddpm or ddim.")

        state = noise
        if on_step is not None:
            on_step(self.num_steps - 1, state)
        for current in range(self.num_steps - 1, -1, -1):
            time = torch.full(
                (len(state),), current, device=state.device, dtype=torch.long
            )
            state = self.ddpm_step(
                model,
                state,
                time,
                labels=labels,
                guidance=guidance,
                clip_x0=clip_x0,
            )
            if on_step is not None:
                on_step(current - 1, state)
        return state
