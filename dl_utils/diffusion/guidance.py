"""Null-label training and classifier-free guidance for diffusion and flow models."""

import torch


def drop_class_labels(labels, *, num_classes, probability):
    """Randomly replace class labels with the CFG null label during training."""
    # Sample an independent drop decision for each label in the (B,) batch.
    drop_mask = torch.rand(len(labels), device=labels.device) < probability
    # The extra embedding at index num_classes represents the null condition.
    return labels.masked_fill(drop_mask, num_classes)


def guided_prediction(model, state, time_steps, labels, guidance):
    """Return the model prediction, optionally applying CFG to epsilon or velocity."""
    # Missing labels or zero guidance select the null-conditioned prediction.
    if labels is None or guidance == 0:
        return model(state, time_steps, None)

    conditional = model(state, time_steps, labels)
    # Unit guidance gives the class-conditioned prediction in one model call.
    if guidance == 1:
        return conditional

    # Use the same state and time for both conditions.
    unconditional = model(state, time_steps, None)
    # Scale the offset from the null prediction. Guidance above 1 extrapolates
    # past the class-conditioned prediction in the same direction.
    return unconditional + guidance * (conditional - unconditional)
