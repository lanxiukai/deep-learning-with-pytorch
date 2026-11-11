"""Diffusion time diagnostics and modern-generation plot settings."""

import torch

from dl_utils.plot._backend import pyplot as plt
from dl_utils.plot.curves import save_loss_panels


def ddim_trajectory_timesteps(diffusion, steps, frames):
    """Select descending DDIM grid points, including initial noise and clean end."""
    if frames < 2:
        raise ValueError("A DDIM trajectory needs at least two frames.")
    grid = diffusion.inference_timesteps(steps).tolist()
    indices = torch.linspace(0, len(grid) - 1, min(frames - 1, len(grid))).round().long()
    return [grid[index] for index in indices.tolist()] + [-1]


def save_noise_schedule(diffusion, path):
    """Plot the actual DDPM buffers; index zero is the first noising step.

    Here a_t and b_t multiply the clean image and noise in q_sample, respectively.
    Posterior mean coefficients are shown separately to avoid notation ambiguity.
    """
    beta = diffusion.betas.detach().cpu()
    alpha = 1 - beta
    alpha_bar = diffusion.alpha_bars.detach().cpu()
    time = torch.arange(diffusion.num_steps)
    panels = (
        (
            "One-step and posterior noise variance",
            {
                r"$\beta_t$": beta,
                r"$\tilde\beta_t$": diffusion.posterior_variance.detach().cpu(),
            },
        ),
        ("One-step signal power", {r"$\alpha_t = 1-\beta_t$": alpha}),
        (
            "Cumulative signal power",
            {r"$\bar\alpha_t = \prod_{s=0}^{t}\alpha_s$": alpha_bar},
        ),
        (
            "Forward signal and noise amplitudes",
            {
                r"$a_t = \sqrt{\bar\alpha_t}$": diffusion.sqrt_alpha_bars.detach().cpu(),
                r"$b_t = \sqrt{1-\bar\alpha_t}$": diffusion.sqrt_one_minus_alpha_bars.detach().cpu(),
            },
        ),
        (
            "Posterior mean coefficients",
            {
                r"$c_{\mathrm{clean}}$": diffusion.posterior_mean_coef_x0.detach().cpu(),
                r"$c_{x_t}$": diffusion.posterior_mean_coef_xt.detach().cpu(),
            },
        ),
        (
            "Signal-to-noise ratio (log scale)",
            {
                r"$\mathrm{SNR}_t = \bar\alpha_t/(1-\bar\alpha_t)$": alpha_bar
                / (1 - alpha_bar),
            },
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for axis, (title, curves) in zip(axes.flat, panels, strict=True):
        for index, (label, values) in enumerate(curves.items()):
            axis.plot(time, values, label=label, linestyle="-" if index == 0 else "--")
        axis.set(title=title, xlabel="Diffusion step t", ylabel="Value")
        axis.legend()
        axis.grid(alpha=0.3)
    axes[1, 2].set_yscale("log")
    fig.suptitle(
        "DDPM noise schedule: "
        + r"$x_t = a_t x_{\mathrm{clean}} + b_t\epsilon$"
        + "\nIndex t=0 is the first noising step; the clean endpoint is t=-1."
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_vp_noise_schedule(sde, path, *, time_min=1e-3):
    """Plot continuous VP rates, marginal amplitudes and SNR over training time."""
    time = torch.linspace(time_min, 1, 1000)
    alpha, sigma = sde.noising_coefficients(time, time)
    panels = (
        ("Noise variance rate", {r"$\beta(t)$": sde.beta(time)}),
        ("Integrated noise rate", {r"$R(t)$": sde.integrated_beta(time)}),
        (
            "Forward signal and noise amplitudes",
            {r"$a(t)$": alpha, r"$b(t)$": sigma},
        ),
        (
            "Signal-to-noise ratio (log scale)",
            {r"$a(t)^2/b(t)^2$": alpha.square() / sigma.square()},
        ),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, (title, curves) in zip(axes.flat, panels, strict=True):
        for index, (label, values) in enumerate(curves.items()):
            axis.plot(time, values, label=label, linestyle="-" if index == 0 else "--")
        axis.set(title=title, xlabel="Continuous time t", ylabel="Value")
        axis.legend()
        axis.grid(alpha=0.3)
    axes[1, 1].set_yscale("log")
    fig.suptitle(r"VP noise schedule: $x_t = a(t)x_{\mathrm{clean}} + b(t)\epsilon$")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_classifier_panels(results, output_dir):
    """Noise-level loss/accuracy curves and per-level confusion counts."""
    times = list(map(float, results))
    save_loss_panels(
        times,
        {
            "Cross entropy": {
                "cross_entropy": [r["cross_entropy"] for r in results.values()]
            },
            "Accuracy": {
                "accuracy": [r["accuracy"] for r in results.values()]
            },
        },
        output_dir / "metrics.png",
        xlabel="Noise time",
        ylabel="Value",
        marker="o",
    )
    fig, axes = plt.subplots(
        1, len(results), figsize=(4 * len(results), 4), squeeze=False
    )
    for axis, (time, record) in zip(axes.flat, results.items(), strict=True):
        counts = record["confusion"]
        threshold = max(max(row) for row in counts) / 2
        axis.imshow(counts, cmap="Blues")
        for row, values in enumerate(counts):
            for column, count in enumerate(values):
                axis.text(
                    column,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    color="white" if count > threshold else "black",
                )
        axis.set(
            title=f"Noise time {time}",
            xlabel="Predicted class",
            ylabel="True class",
            xticks=range(len(counts)),
            yticks=range(len(counts)),
        )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion.png", dpi=160)
    plt.close(fig)


def update_time_bins(metrics, values, position, prefix):
    """Mean per-image errors in thirds of normalized time, with true counts."""
    bins = (position.detach() * 3).long().clamp(0, 2)
    sums = torch.zeros(3, device=values.device).scatter_add_(
        0, bins, values.detach().float()
    )
    # The three time bands are fixed; avoid data-dependent output sizing.
    counts = torch.zeros(3, device=bins.device, dtype=torch.long)
    counts.scatter_add_(0, bins, torch.ones_like(bins))
    for band, total, count in zip(
        ("early", "middle", "late"), sums.tolist(), counts.tolist(), strict=True
    ):
        name = f"{prefix}_{band}"
        metrics.add_totals(name, total, count)


def evaluation_metric_limits(names):
    """Axis bounds for the modern-generation evaluation report."""
    return {
        name: (0, 1)
        for name in names
        if "accuracy" in name
        or name
        in ("feature_precision", "feature_recall", "class_preservation_from_low")
    }
