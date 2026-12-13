"""Shared EMA checkpoints and on-demand construction of diffusion/flow models."""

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
    "dit": ("transformer", "DiffusionTransformer"),
    "autoencoder": ("kl_autoencoder", "KLPerceptualAutoencoder"),
}


def build_model(kind, config):
    """Import only the model family needed by the checkpoint."""
    module, name = _CONSTRUCTORS[kind]
    constructor = getattr(import_module(f"dl_utils.diffusion.{module}"), name)
    if kind == "unet" and config.get("class_conditioning") == "cross_attention":
        config = {**config, "class_conditioning": "bottleneck"}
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


def _fold_class_attention(weights):
    """Compose an older LDM's context, value and output projections for inference."""
    prefix = "class_cross_attention."
    layer = {
        name.removeprefix(prefix): value.double()
        for name, value in weights.items()
        if name.startswith(prefix)
    }
    value_weight = layer["attention.in_proj_weight"].chunk(3)[2]
    value_bias = layer["attention.in_proj_bias"].chunk(3)[2]
    output_weight = layer["attention.out_proj.weight"]
    folded = {
        name: value for name, value in weights.items() if not name.startswith(prefix)
    }
    folded["bottleneck_class_projection.weight"] = (
        output_weight @ value_weight @ layer["context.weight"]
    )
    folded["bottleneck_class_projection.bias"] = (
        output_weight @ (value_weight @ layer["context.bias"] + value_bias)
        + layer["attention.out_proj.bias"]
    )
    return folded


def load_model(path, device: str | torch.device = "cpu") -> tuple[Any, dict[str, Any]]:
    """Reconstruct the EMA model and return its original checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(state["kind"], state["model_config"])
    weights = state["ema"]
    if state["kind"] == "unet" and "class_cross_attention.context.weight" in weights:
        weights = _fold_class_attention(weights)
    model.load_state_dict(weights)
    return model.to(device).eval().requires_grad_(False), state


def checkpoint_reference(path, state=None):
    """Identify a saved dependency snapshot independently of its file location."""
    if state is None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "checkpoint_id": state["checkpoint_id"],
        "kind": state["kind"],
        "model_config": state["model_config"],
    }


def load_codec(path, device, *, snapshot=None) -> tuple[KLPerceptualAutoencoder, float]:
    """Use the run's frozen codec, saving it on the first training run."""
    if snapshot is not None and Path(snapshot).exists():
        path, snapshot = snapshot, None
    codec, state = load_model(path, device)
    if snapshot is not None:
        atomic_torch_save(state, snapshot)
    codec.checkpoint_reference = checkpoint_reference(path, state)
    return codec, float(state["latent_scale"])


def load_latent_generator(path, device, *, task):
    """Load the EMA generator and the matching decoder stored beside it."""
    model, state = load_model(path, device)
    codec, _ = load_codec(Path(path).with_name("codec.pth"), device)
    return model, codec, state
