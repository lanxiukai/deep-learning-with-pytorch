"""DiT's learned-range variance with a continuous-latent Gaussian endpoint."""

import math

import torch

from dl_utils.diffusion.diffusion_ddpm import GaussianDiffusion, _extract


class LearnedVarianceDiffusion(GaussianDiffusion):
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

    def training_losses(self, model, x0, time, noise, labels=None):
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
        return simple + 0.001 * vb, simple, vb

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
