"""Continuous VP-SDE and classifier guidance; time runs from data to noise."""

from __future__ import annotations

import itertools
from typing import Literal

import torch


def _expand(value, sample):
    """Reshape per-sample coefficients from (B,) to (B, 1, ...) for broadcasting."""
    return value.reshape(-1, *((1,) * (sample.ndim - 1)))


class VPSDE:
    """Linear-beta VP: drift=-beta*x/2, diffusion variance rate=beta."""

    beta_min: float = 0.1
    beta_max: float = 20.0

    def __init__(self, beta_min=0.1, beta_max=20.0):
        self.beta_min, self.beta_max = beta_min, beta_max

    def beta(self, time):
        """Return beta(t), the instantaneous noise variance rate."""
        return self.beta_min + time * (self.beta_max - self.beta_min)

    def integrated_beta(self, time):
        """Integrate the linear noise variance rate from time zero to time t."""
        return (
            self.beta_min * time + 0.5 * (self.beta_max - self.beta_min) * time.square()
        )

    def noising_coefficients(self, time, sample):
        """Return the signal/noise evolution coefficients alpha(t) and sigma(t).

        In x_t = alpha(t) * x_0 + sigma(t) * epsilon, alpha scales the signal
        and sigma scales standard Gaussian noise. Both broadcast over sample.
        """
        integral = self.integrated_beta(time)
        alpha = (-0.5 * integral).exp()
        sigma = (-torch.expm1(-integral)).sqrt()
        return _expand(alpha, sample), _expand(sigma, sample)

    def q_sample(self, clean, time, noise=None):
        """Return (x_t, alpha, sigma) from the forward kernel q(x_t | x_0).

        This is the conditional time marginal given the clean sample x_0.
        """
        noise = torch.randn_like(clean) if noise is None else noise
        alpha, sigma = self.noising_coefficients(time, clean)
        return alpha * clean + sigma * noise, alpha, sigma

    def denoise(self, noisy_images, time, predicted_score):
        """Estimate clean images using the VP Tweedie denoising formula.

        The predicted score may include classifier guidance.
        """
        alpha, sigma = self.noising_coefficients(time, noisy_images)
        return (noisy_images + sigma.square() * predicted_score) / alpha

    def drift_diffusion(self, sample, time):
        """Return the forward drift and squared diffusion coefficient g(t)^2."""
        beta = _expand(self.beta(time), sample)
        return -0.5 * beta * sample, beta

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        *,
        steps=50,
        solver: Literal["euler", "heun", "reverse_sde"] = "heun",
        denoise=True,
        classifier=None,
        labels=None,
        guidance=0.0,
        time_min=1e-3,
        time_embedding_scale=1000.0,
    ):
        """Sample VP dynamics using the score model's training-time embedding scale.

        This scale applies to the score network; the separately trained guidance
        classifier retains its own time-input convention.
        With denoise=False, return the state at time_min without a final score call.
        """
        if solver not in ("euler", "heun", "reverse_sde"):
            raise ValueError("solver must be 'euler', 'heun' or 'reverse_sde'.")
        noisy_images = noise.clone()
        times = torch.linspace(1, time_min, steps + 1, device=noisy_images.device)

        def score(x, t):
            """Return the model score with optional classifier guidance."""
            value = model(x, t * time_embedding_scale)
            # Optional: classifier guidance (CG).
            if guidance:
                if classifier is None or labels is None:
                    raise ValueError(
                        "Classifier guidance requires a classifier and labels."
                    )
                with torch.enable_grad():
                    leaf = x.detach().requires_grad_(True)
                    logits = classifier(leaf, t * 1000)
                    selected = logits.log_softmax(-1).gather(1, labels[:, None]).sum()
                    gradient = torch.autograd.grad(selected, leaf)[0]
                value = value + guidance * gradient
            return value

        def sampling_drift(x, t):
            """Return the sampling drift and diffusion variance rate."""
            drift, g2 = self.drift_diffusion(x, t)
            drift = drift - (1 if solver == "reverse_sde" else 0.5) * g2 * score(x, t)
            return drift, g2

        for t, next_t in itertools.pairwise(times):
            delta_t = next_t - t
            batch_t = t.expand(len(noisy_images))
            velocity, g2 = sampling_drift(noisy_images, batch_t)
            proposal = noisy_images + delta_t * velocity
            if solver == "reverse_sde":
                noisy_images = (
                    proposal + (-delta_t * g2).sqrt() * torch.randn_like(noisy_images)
                )
            elif solver == "heun":
                next_velocity, _ = sampling_drift(
                    proposal, next_t.expand(len(noisy_images))
                )
                noisy_images = noisy_images + delta_t * (velocity + next_velocity) / 2
            else:
                noisy_images = proposal
        if not denoise:
            return noisy_images
        t_min = times[-1].expand(len(noisy_images))
        return self.denoise(noisy_images, t_min, score(noisy_images, t_min))
