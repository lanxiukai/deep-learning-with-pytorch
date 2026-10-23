"""Shared EMA checkpoints and on-demand construction of diffusion/flow models."""

import uuid
from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch

from dl_utils.diffusion.data import DATA_DIR, data_config

if TYPE_CHECKING:
    from dl_utils.diffusion.kl_autoencoder import KLPerceptualAutoencoder


_CONSTRUCTORS = {
    "unet": ("unet", "DiffusionUNet"),
    "classifier": ("classifiers", "ImageClassifier"),
    "edm": ("edm", "EDMPreconditioner"),
    "dit": ("transformer", "DiffusionTransformer"),
    "imf": ("improved_mean_flow", "ImprovedMeanFlow"),
    "autoencoder": ("kl_autoencoder", "KLPerceptualAutoencoder"),
    "consistency": ("distillation", "ConsistencyModel"),
    "sr3": ("sr3", "SR3"),
}


def build_model(kind, config):
    """Import only the model family needed by the checkpoint."""
    module, name = _CONSTRUCTORS[kind]
    constructor = getattr(import_module(f"dl_utils.diffusion.{module}"), name)
    if kind == "edm":
        from dl_utils.diffusion.unet import DiffusionUNet

        return constructor(
            DiffusionUNet(**config["network_config"]),
            sigma_data=config.get("sigma_data", 0.5),
        )
    return constructor(**config)


def save_model(
    path, model, kind, *, task=None, data_root=DATA_DIR, augment=True, **metadata
):
    """Save EMA weights using an explicit model kind.

    Foundation tasks keep algorithm settings nested with their dataset metadata;
    latent, super-resolution and distillation entries keep extra fields at the
    top level. Both existing checkpoint layouts remain readable unchanged.
    """
    config = model.config()
    state = {
        "kind": kind,
        "model_config": config,
        "ema": model.state_dict(),
        "data_config": data_config(
            root=data_root,
            image_size=config.get("image_size", 128) if task is not None else 128,
            augment=augment,
        ),
    }
    if task is not None:
        state.update(
            checkpoint_id=uuid.uuid4().hex,
            algorithm={
                "task": task,
                "conditional": config.get("num_classes") is not None,
                **metadata,
            },
        )
    else:
        state.update(metadata)
    torch.save(state, path)


def load_model(path, device: str | torch.device = "cpu") -> tuple[Any, dict[str, Any]]:
    """The concrete model class is determined by the checkpoint metadata."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(state["kind"], state["model_config"])
    model.load_state_dict(state["ema"])
    return model.to(device).eval().requires_grad_(False), state


def load_codec(path, device) -> tuple[KLPerceptualAutoencoder, float]:
    codec, state = load_model(path, device)
    return codec, state["latent_scale"]
