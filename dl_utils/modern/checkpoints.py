"""Save EMA weights and reconstruct current model definitions."""

from typing import Any

import torch

from dl_utils.diffusion.checkpoints import build_model as build_foundation_model
from dl_utils.diffusion.diffusion_unet import DiffusionUNet
from dl_utils.modern.consistency import ConsistencyModel
from dl_utils.modern.edm import EDMPreconditioner
from dl_utils.modern.improved_mean_flow import ImprovedMeanFlow
from dl_utils.modern.kl_autoencoder import KLPerceptualAutoencoder
from dl_utils.modern.sr3 import SR3
from dl_utils.modern.transformer import DiffusionTransformer


def build_model(kind, config):
    if kind == "edm":
        return EDMPreconditioner(DiffusionUNet(**config["network_config"]))
    constructors = {
        "dit": DiffusionTransformer,
        "imf": ImprovedMeanFlow,
        "autoencoder": KLPerceptualAutoencoder,
        "consistency": ConsistencyModel,
        "sr3": SR3,
    }
    if kind in constructors:
        return constructors[kind](**config)
    return build_foundation_model(kind, config)


def save_model(path, model, kind, **extra):
    torch.save(
        {
            "kind": kind,
            "model_config": model.config(),
            "ema": model.state_dict(),
            **extra,
        },
        path,
    )


def load_model(path, device: str | torch.device = "cpu") -> tuple[Any, dict[str, Any]]:
    """The concrete model class is determined by the checkpoint metadata."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(state["kind"], state["model_config"])
    model.load_state_dict(state["ema"])
    return model.to(device).eval().requires_grad_(False), state


def load_codec(path, device) -> tuple[KLPerceptualAutoencoder, float]:
    codec, state = load_model(path, device)
    return codec, state["latent_scale"]
