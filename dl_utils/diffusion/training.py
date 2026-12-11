"""Epoch-boundary state recovery for explicit modern diffusion lesson loops."""

import copy
from pathlib import Path

from dl_utils.diffusion.data import data_config
from dl_utils.filesystem import directories
from dl_utils.training.checkpoints import (
    atomic_torch_save,
    load_training_checkpoint,
    make_training_checkpoint,
)


def training_recipe(loader, data_root, *, augment, seed, ema_decay, **algorithm):
    """Keep the data and update settings required to resume the same experiment."""
    return {
        "data": data_config(root=data_root, augment=augment),
        "batch_size": loader.batch_size,
        "num_workers": loader.num_workers,
        "seed": seed,
        "ema_decay": ema_decay,
        **algorithm,
    }


class TrainingRun:
    """Keep online/EMA/auxiliary weights, optimizers, RNG and history together.

    The caller owns models, the algorithm recipe and every training update.
    ``EPOCHS`` is a total budget and may increase on resume; it is not a recipe
    field. Restore at epoch boundaries with the same data and loader settings.
    """

    def __init__(self, output_dir, *, models, optimizers, recipe, resume_from=None):
        self.output_dir = Path(output_dir)
        self.training_dir = self.output_dir / "training"
        self.path = self.output_dir / "training.pth"
        self.models, self.optimizers = dict(models), dict(optimizers)
        self.metadata = {
            "recipe": copy.deepcopy(recipe),
            "model_configs": {
                name: copy.deepcopy(model.config())
                for name, model in self.models.items()
                if hasattr(model, "config")
            },
        }
        self.start_epoch, self.state = 0, {}
        if resume_from is not None:
            saved = load_training_checkpoint(
                resume_from,
                models=self.models,
                optimizers=self.optimizers,
                expected_metadata={"model_configs": self.metadata["model_configs"]},
            )
            saved_recipe = saved["metadata"]["recipe"]
            for name, value in recipe.items():
                if saved_recipe.get(name) != value:
                    raise ValueError(f"Checkpoint metadata mismatch for {name!r}.")
            self.start_epoch = saved["epoch"]
            self.state = copy.deepcopy(saved["training_state"])
            self.training_dir.mkdir(parents=True, exist_ok=True)
        else:
            directories.reset_dir(self.training_dir)

    def restore_metrics(self, metrics):
        """Continue the saved curves even when resuming into another run directory."""
        history = self.state.get("history")
        if history is not None:
            expected = set(metrics.history) | {
                f"{name}_examples" for name in metrics.names
            }
            if not expected.issubset(history):
                raise ValueError("Training metric fields changed since the checkpoint.")
            metrics.history = {
                name: values for name, values in history.items() if name in expected
            }

    def save(self, epoch, *, metrics, **state):
        self.state = {**state, "history": copy.deepcopy(metrics.history)}
        payload = make_training_checkpoint(
            epoch=epoch,
            models=self.models,
            optimizers=self.optimizers,
            training_state=self.state,
            metadata=self.metadata,
        )
        return atomic_torch_save(payload, self.path)
