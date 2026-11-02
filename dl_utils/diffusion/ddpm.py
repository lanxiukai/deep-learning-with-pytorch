"""Epsilon-prediction DDPM and DDIM with optional sampling noise.

Index t=0 is the first noising step; t=-1 is the clean endpoint.
DDPM visits adjacent steps. DDIM may skip steps while keeping the same x0
and epsilon estimate for each reverse transition.

Reading guide: "Shared core" marks the schedule, noising and prediction helpers
reused by the lessons, plus the DDPM/DDIM sampling paths. "Optional" marks CFG,
stochastic DDIM (eta > 0) and DiT learned variance. For unconditional DDPM/DDIM,
start with GaussianDiffusion, labels=None, guidance=1 and eta=0.
"""

import itertools
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

# Shared core: forward schedule and closed-form Gaussian coefficients.


def linear_beta_schedule(num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
    """Generate the per-step noise variances beta_t."""
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer.")
    if not 0 < beta_start <= beta_end < 1:
        raise ValueError("Expected 0 < beta_start <= beta_end < 1.")
    return torch.linspace(beta_start, beta_end, num_steps)  # (T,), T = num_steps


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
        # Shared core: schedule and forward noising scales, each shaped (T,).
        "betas": betas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": alpha_bars.sqrt(),
        "sqrt_one_minus_alpha_bars": (1 - alpha_bars).sqrt(),
        # Shared core: adjacent-step Gaussian posterior for DDPM.
        "posterior_variance": betas * (1 - previous_alpha_bars) / (1 - alpha_bars),
        "posterior_mean_coef_x0": betas * previous_alpha_bars.sqrt() / (1 - alpha_bars),
        "posterior_mean_coef_xt": alphas.sqrt()
        * (1 - previous_alpha_bars)
        / (1 - alpha_bars),
        # Shared core: DDIM endpoint lookup, shaped (T + 1,).
        "alpha_bars_with_clean": alpha_bars_with_clean,
    }


def _extract(values, time_steps, sample):
    """Select one coefficient per image and broadcast over its pixels."""
    # Shared core: time_steps (B,) selects coefficients shaped (B, 1, 1, 1)
    # for an image/latent sample shaped (B, C, H, W).
    # values: (T,), return: (B, 1, 1, 1)
    return values[time_steps].reshape(len(sample), *([1] * (sample.ndim - 1)))


# Shared core: fixed-variance noising and DDPM/DDIM sampling.


class GaussianDiffusion(nn.Module):
    """Share the forward process and provide DDPM/DDIM reverse transitions.

    For the first reading pass, use labels=None and guidance=1; DDIM eta=0
    takes the deterministic path. The CFG helpers and DiT extension follow below.
    """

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
        # Shared core: precompute fixed coefficients and store them as buffers.
        self.num_steps = num_steps
        betas = linear_beta_schedule(
            num_steps, beta_start=beta_start, beta_end=beta_end
        )
        buffers = build_diffusion_coefficients(betas)
        # dict_items (items view, i.e. key-value pairs view)
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def _scales(self, time_steps, sample):
        """Broadcast sqrt(alpha_bar_t) and sqrt(1-alpha_bar_t) to each sample."""
        # Shared core: per-image signal/noise scales, shaped (B, 1, 1, 1).
        signal = _extract(self.sqrt_alpha_bars, time_steps, sample)
        sigma = _extract(self.sqrt_one_minus_alpha_bars, time_steps, sample)
        return signal, sigma

    def _ddim_scales(self, time_steps, target_time_steps, sample, eta=0.0):
        """Return clean, retained-direction and fresh-noise scales for t -> s.

        time_steps indexes current t; target_time_steps indexes the destination s.
        The dictionary values have shape (B, 1, 1, 1) for image/latent samples.
        They correspond to a_s, r_(t->s) and sigma_(t->s), respectively.
        """
        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1.")

        # Shared core (DDIM): s may skip steps; s=-1 is the clean endpoint.
        target_alpha_bar = _extract(
            self.alpha_bars_with_clean, target_time_steps + 1, sample
        )
        clean_scale = target_alpha_bar.sqrt()
        direction_variance = 1 - target_alpha_bar
        noise_scale = torch.zeros_like(clean_scale)

        # Optional: eta>0 allocates some target noise variance to fresh noise.
        # With eta=0, retain the entire noise direction and add no fresh noise.
        if eta > 0:
            alpha_bar = _extract(self.alpha_bars, time_steps, sample)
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

    def q_sample(self, clean, time_steps, noise):
        """q(x_t | x_clean): scale the clean image and add Gaussian noise."""
        # Shared core: clean, noise and the resulting x_t share (B, C, H, W).
        signal, sigma = self._scales(time_steps, clean)
        return signal * clean + sigma * noise

    def estimate_clean(self, noisy, time_steps, epsilon, clip_x0=(-1, 1)):
        """Estimate the clean endpoint from x_t and the predicted epsilon."""
        # Shared core: invert forward noising; all image tensors are (B, C, H, W).
        signal, sigma = self._scales(time_steps, noisy)
        clean = (noisy - sigma * epsilon) / signal
        # Pixel-space default: clip to [-1, 1]; latent-space callers pass None.
        return clean.clamp(*clip_x0) if clip_x0 is not None else clean

    def q_posterior(self, clean, noisy, time_steps):
        """Return the mean and variance of q(x_{t-1} | x_t, x_clean)."""
        # Shared core: combine clean and noisy images with posterior coefficients.
        mean = (
            _extract(self.posterior_mean_coef_x0, time_steps, noisy) * clean
            + _extract(self.posterior_mean_coef_xt, time_steps, noisy) * noisy
        )
        return mean, _extract(self.posterior_variance, time_steps, noisy)

    def p_mean_variance(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Reverse Gaussian parameters; the learned-variance subclass overrides this."""
        # Shared core: predict epsilon -> estimate clean -> reverse mean/variance.
        # With labels=None, _guided_output is one model call; CFG is optional.
        epsilon = self._guided_output(model, noisy, time_steps, labels, guidance)
        clean = self.estimate_clean(noisy, time_steps, epsilon, clip_x0)
        return self.q_posterior(clean, noisy, time_steps)

    def ddpm_step(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        """Sample one reverse Gaussian step; t=0 adds no noise.

        Pixel-space callers clip to [-1, 1]; latent-space callers pass None.
        """
        # Shared core (DDPM): Gaussian update from t to t-1.
        mean, variance = self.p_mean_variance(
            model, noisy, time_steps, labels=labels, guidance=guidance, clip_x0=clip_x0
        )
        # At t=0, return the mean at the clean endpoint without added noise.
        active = (time_steps > 0).reshape(len(noisy), *([1] * (noisy.ndim - 1)))
        return mean + active * variance.sqrt() * torch.randn_like(noisy)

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
        """Take a DDIM step; eta in [0, 1] controls fresh noise (0 disables it)."""
        # Shared core (DDIM): compute the coefficients for the chosen time pair.
        scales = self._ddim_scales(time_steps, target_time_steps, noisy, eta)

        # Shared core (DDIM): predict epsilon and estimate the clean image.
        epsilon = self._guided_output(model, noisy, time_steps, labels, guidance)
        clean = self.estimate_clean(noisy, time_steps, epsilon, clip_x0)
        if clip_x0 is not None:
            # Keep the DDIM noise direction consistent with the clipped image.
            signal, sigma = self._scales(time_steps, noisy)
            epsilon = (noisy - signal * clean) / sigma

        # Shared core (DDIM): combine the clean estimate and retained noise direction.
        state = scales["clean_scale"] * clean + scales["direction_scale"] * epsilon

        # Optional: add fresh noise only when needed; eta=0 and s=-1 consume none.
        if eta > 0 and torch.any(scales["noise_scale"] > 0):
            state = state + scales["noise_scale"] * torch.randn_like(noisy)
        return state

    def inference_timesteps(self, steps):
        """Select a descending DDIM grid within the training noise schedule."""
        # Shared core (DDIM): choose how many reverse transitions to evaluate.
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
        """Start from supplied Gaussian noise; eta controls DDIM noise only.

        DDPM uses all num_steps; steps chooses the DDIM grid length.
        Unconditional sampling uses labels=None and guidance=1.
        on_step(time_step, state) observes the initial noise and each update;
        time_step=-1 identifies the final clean endpoint.
        """
        if method not in ("ddpm", "ddim"):
            raise ValueError("Sampling method must be ddpm or ddim.")
        # Shared core 1: select adjacent DDPM steps or a DDIM subschedule.
        sampling_time_steps = (
            range(self.num_steps - 1, -1, -1)
            if method == "ddpm"
            else self.inference_timesteps(steps).tolist()
        )
        # Shared core 2: initialize (B, C, H, W) state and append clean endpoint -1.
        state = noise
        if on_step is not None:
            on_step(sampling_time_steps[0], state)
        for current_time_step, target_time_step in itertools.pairwise(
            [*sampling_time_steps, -1]
        ):
            time_steps = torch.full(
                (len(state),),
                current_time_step,
                device=state.device,
                dtype=torch.long,
            )
            # Shared core 3: update the batch while preserving its tensor shape.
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
                target_time_steps = torch.full_like(time_steps, target_time_step)
                state = self.ddim_step(
                    model,
                    state,
                    time_steps,
                    target_time_steps,
                    eta=eta,
                    labels=labels,
                    guidance=guidance,
                    clip_x0=clip_x0,
                )
            if on_step is not None:
                on_step(target_time_step, state)
        # Shared core 4: return the final clean-image/latent estimate.
        return state

    def _guided_output(self, model, noisy, time_steps, labels, guidance):
        """Predict epsilon; DiT overrides this to separate its variance head."""
        # Shared core: obtain the noise prediction through the helper below.
        # Optional CFG is inactive when labels=None or guidance=1.
        return guided_prediction(model, noisy, time_steps, labels, guidance)


# Optional CFG: drop training labels and combine predictions during sampling.


def drop_class_labels(labels, *, num_classes, probability, return_mask=False):
    """Randomly replace class labels with the CFG null label during training.

    Input and output labels have shape (B,). The extra embedding at index
    num_classes represents the null condition; the input labels are unchanged.
    Each sample drops its label independently with the given probability.
    With return_mask=True, return (condition_labels, drop_mask), where drop_mask
    is a Boolean (B,) tensor identifying the labels selected by this call.
    """
    if not 0 <= probability <= 1:
        raise ValueError("Label-drop probability must be between 0 and 1.")
    drop_mask = torch.rand(len(labels), device=labels.device) < probability
    condition_labels = labels.masked_fill(drop_mask, num_classes)
    if return_mask:
        return condition_labels, drop_mask
    return condition_labels


def guided_prediction(model, state, time_steps, labels, guidance):
    """Return the model prediction, optionally applying CFG to epsilon or velocity."""
    # Shared core: one model call; unconditional models receive labels=None.
    conditional = model(state, time_steps, labels)
    if labels is None or guidance == 1:
        return conditional

    # Optional: CFG mixes conditional and null-class predictions.
    unconditional = model(state, time_steps, None)
    return unconditional + guidance * (conditional - unconditional)


# Optional: DiT learned variance and its loss container; skip for basic DDPM/DDIM.


class DiffusionLosses(NamedTuple):
    """Per-image losses; total includes the weighted variational term."""

    total: torch.Tensor
    epsilon_mse: torch.Tensor
    variational_loss: torch.Tensor


class LearnedVarianceDiffusion(GaussianDiffusion):
    """DiT learned-range variance with a continuous-latent Gaussian endpoint.

    Sampling shares the base-class clipping policy: pass clip_x0=None for latents.
    Only epsilon is guided; the variance head stays conditional.
    """

    def __init__(self, num_steps=1000, *, beta_start=1e-4, beta_end=0.02):
        super().__init__(num_steps, beta_start=beta_start, beta_end=beta_end)
        # Optional (DiT): bounds for a learned log-variance at each time step.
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
        # Optional (DiT): split (B, 2C, H, W) into epsilon and variance heads.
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
        # Optional (DiT): epsilon MSE plus a weighted variational loss for variance.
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

    def p_mean_variance(
        self, model, noisy, time_steps, *, labels=None, guidance=1.0, clip_x0=(-1, 1)
    ):
        # Optional (DiT): share the mean calculation and predict the variance.
        epsilon, variance_head = self._predict_heads(
            model, noisy, time_steps, labels, guidance
        )
        clean = self.estimate_clean(noisy, time_steps, epsilon, clip_x0=clip_x0)
        mean = self.q_posterior(clean, noisy, time_steps)[0]
        variance = self.log_variance(variance_head, time_steps, noisy).exp()
        return mean, variance
