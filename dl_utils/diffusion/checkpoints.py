"""Save trained weights and reconstruct the two foundation model types."""

import uuid

import torch

from dl_utils.diffusion.classifiers import ImageClassifier
from dl_utils.diffusion.data import data_config
from dl_utils.diffusion.diffusion_unet import DiffusionUNet


def build_model(kind, config):
    return {"unet": DiffusionUNet, "classifier": ImageClassifier}[kind](**config)


def save_model(path, model, task, **algorithm):
    config = model.config()
    torch.save(
        {
            "checkpoint_id": uuid.uuid4().hex,
            "kind": "classifier" if isinstance(model, ImageClassifier) else "unet",
            "model_config": config,
            "data_config": data_config(image_size=config.get("image_size", 128)),
            "algorithm": {
                "task": task,
                "conditional": config.get("num_classes") is not None,
                **algorithm,
            },
            "ema": model.state_dict(),
        },
        path,
    )


def load_model(path, device: str | torch.device = "cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(state["kind"], state["model_config"])
    model.load_state_dict(state["ema"])
    return model.to(device).eval().requires_grad_(False), state
