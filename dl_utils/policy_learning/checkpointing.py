"""Restore trained policy networks from local checkpoints."""

from pathlib import Path

import torch

from dl_utils.training.checkpoints import load_training_checkpoint


def completed_policy_run(root: Path) -> Path:
    """Find the fixed training output, with support for older run directories."""
    if (root / "run_metrics.json").is_file():
        return root
    return max(path for path in root.iterdir() if (path / "run_metrics.json").is_file())


def load_policy(path):
    """Load trusted local experiment checkpoints; do not restore training RNGs."""
    from dl_utils.policy_learning.generative_networks import (
        diffusion_models,
        fql_models,
    )

    payload = torch.load(path, map_location="cpu", weights_only=False)
    extra = payload["training_state"]["extra"]
    recipe = extra["recipe"]
    models = (
        diffusion_models(recipe)
        if recipe["branch"] == "diffusion"
        else fql_models(recipe)
    )
    load_training_checkpoint(path, models=models, restore_random_state=False)
    for model in models.values():
        model.eval()
    return models, extra


def load_gaussian_policy(path):
    """Load an internally produced checkpoint's actor without loading its dataset."""
    from dl_utils.policy_learning.normalized_policies import NormalizedGaussianPolicy

    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["training_state"]["extra"]["policy_config"]
    policy = NormalizedGaussianPolicy(**config)
    policy.load_state_dict(payload["models"]["actor"])
    return policy.eval(), payload["training_state"]["counters"]
