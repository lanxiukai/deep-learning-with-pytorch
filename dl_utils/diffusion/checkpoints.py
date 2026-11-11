"""Shared EMA checkpoints and on-demand construction of diffusion/flow models."""

import math
import uuid
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from dl_utils.diffusion.data import DATA_DIR, data_config
from dl_utils.training.checkpoints import atomic_torch_save

if TYPE_CHECKING:
    from dl_utils.diffusion.kl_autoencoder import KLPerceptualAutoencoder


_CONSTRUCTORS = {
    "unet": ("unet", "TimeConditionedUNet"),
    "classifier": ("classifiers", "ImageClassifier"),
    "edm": ("edm", "EDMPreconditioner"),
    "dit": ("transformer", "DiffusionTransformer"),
    "imf": ("flow_matching", "ImprovedMeanFlow"),
    "autoencoder": ("kl_autoencoder", "KLPerceptualAutoencoder"),
    "consistency": ("edm", "ConsistencyModel"),
    "sr3": ("sr3", "SR3"),
}


def build_model(kind, config):
    """Import only the model family needed by the checkpoint."""
    module, name = _CONSTRUCTORS[kind]
    constructor = getattr(import_module(f"dl_utils.diffusion.{module}"), name)
    if kind == "edm":
        from dl_utils.diffusion.unet import TimeConditionedUNet

        return constructor(
            TimeConditionedUNet(**config["network_config"]),
            sigma_data=config["sigma_data"],
        )
    return constructor(**config)


def save_model(
    path, model, kind, *, task=None, data_root=DATA_DIR, augment=True, **metadata
):
    """Save EMA weights using an explicit model kind.

    Foundation task settings are stored under algorithm. Modern lessons pass
    their explicit recipe and dependency records as top-level metadata.
    """
    config = model.config()
    state = {
        "checkpoint_id": uuid.uuid4().hex,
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
            algorithm={
                "task": task,
                "conditional": config.get("num_classes") is not None,
                **metadata,
            },
        )
    else:
        state.update(metadata)
    atomic_torch_save(state, path)


def load_model(path, device: str | torch.device = "cpu") -> tuple[Any, dict[str, Any]]:
    """The concrete model class is determined by the checkpoint metadata."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(state["kind"], state["model_config"])
    model.load_state_dict(state["ema"])
    return model.to(device).eval().requires_grad_(False), state


def checkpoint_reference(path, state=None):
    """Identify a saved dependency snapshot independently of its file location."""
    if state is None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["checkpoint_id"]
    if not isinstance(identity, str) or not identity:
        raise ValueError("checkpoint_id must be a nonempty snapshot identifier.")
    return {
        "checkpoint_id": identity,
        "kind": state["kind"],
        "model_config": state["model_config"],
    }


def validate_latent_codec(model, codec):
    """Check the spatial and channel contract before latent generation."""
    if (model.in_channels, model.sample_size) != (
        codec.latent_channels,
        codec.latent_size,
    ):
        raise ValueError("Generator channels or spatial size do not match the codec.")


def snapshot_checkpoint(source, destination, *, expected=None):
    """Preserve a frozen dependency alongside the model that uses its coordinates."""
    state = torch.load(source, map_location="cpu", weights_only=True)
    reference = checkpoint_reference(source, state)
    if expected is not None and reference != expected:
        raise ValueError("Dependency changed after it was loaded.")
    destination = Path(destination)
    if destination.exists():
        if checkpoint_reference(destination) != reference:
            raise ValueError(
                "Run directory contains another dependency; use a separate OUTPUT_DIR."
            )
    else:
        atomic_torch_save(state, destination)
    return reference


def load_codec(path, device, *, expected=None) -> tuple[KLPerceptualAutoencoder, float]:
    codec, state = load_model(path, device)
    if state["kind"] != "autoencoder":
        raise ValueError("A latent generator requires an autoencoder checkpoint.")
    reference = checkpoint_reference(path, state)
    if expected is not None and reference != expected:
        raise ValueError(
            "Codec checkpoint does not match the generator's training codec."
        )
    scale = float(state["latent_scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The calibrated latent scale must be finite and positive.")
    codec.checkpoint_reference = reference
    return codec, scale
