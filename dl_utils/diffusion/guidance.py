"""Null-label training and classifier-free guidance for diffusion and flow models."""

import torch


def drop_class_labels(labels, *, num_classes, probability):
    """Randomly replace class labels with the CFG null label during training.

    Input and output labels have shape (B,). The extra embedding at index
    num_classes represents the null condition.
    Each sample drops its label independently with the given probability.
    """
    drop_mask = torch.rand(len(labels), device=labels.device) < probability
    return labels.masked_fill(drop_mask, num_classes)


def guided_prediction(model, state, time_steps, labels, guidance):
    """Return the model prediction, optionally applying CFG to epsilon or velocity."""
    if labels is None or guidance == 0:
        return model(state, time_steps, None)

    conditional = model(state, time_steps, labels)
    if guidance == 1:
        return conditional
    unconditional = model(state, time_steps, None)
    return unconditional + guidance * (conditional - unconditional)
