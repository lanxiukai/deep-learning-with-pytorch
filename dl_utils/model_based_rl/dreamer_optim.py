"""Fixed-version LaProp: tensor AGC, bias-corrected RMS, then momentum."""

import math
from collections.abc import Callable
from typing import overload

import torch


class LaProp(torch.optim.Optimizer):
    """One joint optimizer; schedules count completed optimizer updates.

    Matches e01491fa opt.py/configs: beta2=.999 (Nature text says .99),
    epsilon outside sqrt, tensor L2 AGC, no Nesterov or weight decay.
    Warmup's first update has learning rate zero, as in the Optax schedule.
    """

    def __init__(
        self,
        parameters,
        lr=4e-5,
        *,
        beta1=0.9,
        beta2=0.999,
        eps=1e-20,
        agc=0.3,
        pmin=1e-3,
        warmup=1000,
    ):
        super().__init__(
            parameters,
            {
                "lr": lr,
                "beta1": beta1,
                "beta2": beta2,
                "eps": eps,
                "agc": agc,
                "pmin": pmin,
                "warmup": warmup,
            },
        )
        self.updates = 0
        self.last_stats = {}

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError(
                "The teaching loop supplies all joint gradients before step()."
            )
        for group in self.param_groups:
            for parameter in group["params"]:
                if (
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                ):
                    raise FloatingPointError(
                        "Nonfinite gradient; no optimizer update was accepted."
                    )
        clipped, total, squared_norm = 0, 0, 0.0
        for group in self.param_groups:
            beta1, beta2 = group["beta1"], group["beta2"]
            learning_rate = group["lr"] * (
                min(1.0, self.updates / group["warmup"]) if group["warmup"] else 1.0
            )
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                norm = torch.linalg.vector_norm(gradient)
                upper = group["agc"] * torch.linalg.vector_norm(parameter).clamp_min(
                    group["pmin"]
                )
                factor = torch.minimum(
                    torch.ones_like(norm), upper / norm.clamp_min(1e-30)
                )
                gradient = gradient * factor
                clipped += int(factor < 1)
                total += 1
                squared_norm += float(norm.square())
                state = self.state[parameter]
                if not state:
                    state["square"] = torch.zeros_like(parameter)
                    state["momentum"] = torch.zeros_like(parameter)
                state["square"].mul_(beta2).addcmul_(
                    gradient, gradient, value=1 - beta2
                )
                square = state["square"] / (1 - beta2 ** (self.updates + 1))
                normalized = gradient / (square.sqrt() + group["eps"])
                state["momentum"].mul_(beta1).add_(normalized, alpha=1 - beta1)
                momentum = state["momentum"] / (1 - beta1 ** (self.updates + 1))
                parameter.add_(momentum, alpha=-learning_rate)
        self.updates += 1
        self.last_stats = {
            "gradient_norm": math.sqrt(squared_norm),
            "agc_fraction": clipped / max(1, total),
        }
        return None

    def state_dict(self):
        result = super().state_dict()
        result["updates"] = self.updates
        return result

    def load_state_dict(self, state_dict):
        state_dict = state_dict.copy()
        self.updates = state_dict.pop("updates")
        super().load_state_dict(state_dict)
