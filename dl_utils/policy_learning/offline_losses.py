"""Expectile, advantage-weight and stratified continuous-CQL primitives."""

import math

import torch


def expectile_loss(residual, expectile):
    return torch.where(residual >= 0, expectile, 1 - expectile) * residual.square()


@torch.no_grad()
def advantage_weights(advantage, inverse_temperature=3.0, maximum=100.0):
    return (inverse_temperature * advantage).clamp(max=math.log(maximum)).exp()


def cql_penalty(data_q, candidate_q, proposal_log_prob, *, temperature=1.0):
    """Equal-size full-support strata estimate the same physical-action integral.

    candidate_q/log_prob have shape [B,M,1]; data_q is [B,1]. Each stratum
    contributes equally many independent draws, corrected with its OWN density.
    Averaging all M importance estimates is a stratified average of complete
    integral estimators, not a mixture-density denominator approximation.
    """
    scores = candidate_q / temperature - proposal_log_prob.detach()
    integral = temperature * (
        torch.logsumexp(scores, dim=1) - math.log(candidate_q.shape[1])
    )
    return integral - data_q
