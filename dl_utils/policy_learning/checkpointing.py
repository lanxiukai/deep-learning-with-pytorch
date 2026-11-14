"""Explicit network reconstruction for portable policy evaluation."""

import torch

from dl_utils.deep_rl.targets import make_target
from dl_utils.policy_learning.generative_networks import (
    FlowTeacher,
    GaussianBC,
    OneStepActor,
    TemporalUNet,
    TwinQ,
)
from dl_utils.training.checkpoints import load_training_checkpoint


def diffusion_models(recipe):
    if recipe["method"] == "diffusion_policy":
        model = TemporalUNet(
            recipe["observation_dim"],
            recipe["action_dim"],
            recipe["observation_horizon"],
            recipe["width"],
        )
    else:
        model = GaussianBC(
            recipe["observation_dim"] * recipe["observation_horizon"],
            (recipe["prediction_horizon"], recipe["action_dim"]),
            recipe["width"],
        )
    return {"policy": model}


def fql_models(recipe):
    dims = recipe["observation_dim"], recipe["action_dim"], recipe["width"]
    if recipe["method"] == "gaussian_bc":
        return {"policy": GaussianBC(dims[0], (dims[1],), dims[2])}
    if recipe["method"] == "flow_bc":
        return {"teacher": FlowTeacher(*dims)}
    critic = TwinQ(*dims)
    return {
        "teacher": FlowTeacher(*dims),
        "student": OneStepActor(*dims),
        "critic": critic,
        "target_critic": make_target(critic),
    }


def load_policy(path):
    """Load trusted local experiment checkpoints; do not restore training RNGs."""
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
