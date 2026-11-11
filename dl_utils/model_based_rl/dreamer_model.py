"""Low-dimensional discrete DreamerV3 networks, without an experiment runner.

Layer counts, grouped gated recurrence, RMSNorm, SiLU and output initializers
follow official e01491fa. The CPU profile reduces widths, not loss mechanisms.
"""

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from dl_utils.model_based_rl.dreamer_distributions import (
    ReturnScale,
    categorical_probabilities,
    categorical_sample,
    symexp_bins,
    symlog,
)


@dataclass(frozen=True)
class DreamerConfig:
    observation_dim: int = 4
    num_actions: int = 2
    deter: int = 128
    hidden: int = 32
    stoch: int = 8
    classes: int = 4
    units: int = 32
    blocks: int = 8
    bins: int = 255
    unimix: float = 0.01
    actor_unimix: float = 0.01
    free_nats: float = 1.0
    horizon: int = 333
    imag_length: int = 15
    lam: float = 0.95
    entropy: float = 3e-4
    slow_rate: float = 0.02

    def __post_init__(self):
        widths = (
            self.observation_dim,
            self.num_actions,
            self.deter,
            self.hidden,
            self.stoch,
            self.classes,
            self.units,
            self.blocks,
            self.imag_length,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in widths
        ):
            raise ValueError(
                "Network widths and imagination length must be positive integers."
            )
        if self.deter % self.blocks or self.classes < 2 or self.num_actions < 2:
            raise ValueError(
                "deter must divide into blocks; categorical spaces need at least two classes."
            )
        if self.horizon <= 1 or self.bins < 3 or self.bins % 2 != 1:
            raise ValueError(
                "horizon must exceed one and bins must be odd and at least three."
            )

    @property
    def discount(self):
        return 1 - 1 / self.horizon


def dense(input_dim: int, output_dim: int, scale: float = 1.0) -> nn.Linear:
    layer = nn.Linear(input_dim, output_dim)
    std = 1.1368 / math.sqrt(input_dim)
    nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.zero_()
    return layer


def hidden_mlp(input_dim: int, units: int, layers: int) -> nn.Sequential:
    sequence = []
    for _ in range(layers):
        sequence.extend(
            (dense(input_dim, units), nn.RMSNorm(units, eps=1e-4), nn.SiLU())
        )
        input_dim = units
    return nn.Sequential(*sequence)


def head(
    input_dim: int, output_dim: int, units: int, layers: int, scale=1.0
) -> nn.Sequential:
    return nn.Sequential(
        hidden_mlp(input_dim, units, layers), dense(units, output_dim, scale)
    )


class BlockLinear(nn.Module):
    def __init__(self, input_per_block: int, output_per_block: int, blocks: int):
        super().__init__()
        self.blocks = blocks
        self.weight = nn.Parameter(
            torch.empty(blocks, input_per_block, output_per_block)
        )
        self.bias = nn.Parameter(torch.zeros(blocks * output_per_block))
        # Official Initializer.compute_fans includes the leading block axis.
        std = 1.1368 / math.sqrt(blocks * input_per_block)
        nn.init.trunc_normal_(self.weight, std=std, a=-2 * std, b=2 * std)

    def forward(self, inputs: Tensor) -> Tensor:
        grouped = inputs.reshape(*inputs.shape[:-1], self.blocks, self.weight.shape[1])
        outputs = torch.einsum("...gi,gio->...go", grouped, self.weight)
        return outputs.flatten(-2) + self.bias


class RSSM(nn.Module):
    def __init__(self, config: DreamerConfig):
        super().__init__()
        self.config = config
        self.memory_embed = hidden_mlp(config.deter, config.hidden, 1)
        self.stochastic_embed = hidden_mlp(
            config.stoch * config.classes, config.hidden, 1
        )
        self.action_embed = hidden_mlp(config.num_actions, config.hidden, 1)
        per_group = config.deter // config.blocks
        self.group_hidden = BlockLinear(
            per_group + 3 * config.hidden, per_group, config.blocks
        )
        self.group_norm = nn.RMSNorm(config.deter, eps=1e-4)
        self.group_gates = BlockLinear(per_group, 3 * per_group, config.blocks)
        self.prior = head(config.deter, config.stoch * config.classes, config.hidden, 2)
        self.posterior = head(
            config.deter + config.units, config.stoch * config.classes, config.hidden, 1
        )

    def initial(self, batch_size: int):
        device = self.group_gates.weight.device
        return {
            "h": torch.zeros(batch_size, self.config.deter, device=device),
            "z": torch.zeros(
                batch_size, self.config.stoch, self.config.classes, device=device
            ),
        }

    def core(self, state, action: Tensor) -> Tensor:
        h, z = state["h"], state["z"]
        action = action / action.detach().abs().clamp_min(1.0)
        mixed = torch.cat(
            (
                self.memory_embed(h),
                self.stochastic_embed(z.flatten(-2)),
                self.action_embed(action),
            ),
            -1,
        )
        grouped = torch.cat(
            (
                h.reshape(
                    -1, self.config.blocks, self.config.deter // self.config.blocks
                ),
                mixed[:, None].expand(-1, self.config.blocks, -1),
            ),
            -1,
        )
        inputs = torch.nn.functional.silu(
            self.group_norm(self.group_hidden(grouped.flatten(-2)))
        )
        gates = self.group_gates(inputs).reshape(
            -1, self.config.blocks, 3, self.config.deter // self.config.blocks
        )
        reset, candidate, update = [
            gates[:, :, index].flatten(-2) for index in range(3)
        ]
        candidate = torch.tanh(reset.sigmoid() * candidate)
        update = (update - 1).sigmoid()
        return update * candidate + (1 - update) * h

    def observe_step(
        self,
        state,
        token: Tensor,
        previous_action: Tensor,
        is_first: Tensor,
        generator: torch.Generator,
    ):
        mask = (~is_first.bool()).float()
        state = {"h": state["h"] * mask[:, None], "z": state["z"] * mask[:, None, None]}
        h = self.core(state, previous_action * mask[:, None])
        shape = (*h.shape[:-1], self.config.stoch, self.config.classes)
        prior = categorical_probabilities(
            self.prior(h).reshape(shape), self.config.unimix
        )
        posterior = categorical_probabilities(
            self.posterior(torch.cat((h, token), -1)).reshape(shape), self.config.unimix
        )
        state = {"h": h, "z": categorical_sample(posterior, generator)}
        return state, posterior, prior

    def imagine_step(self, state, action: Tensor, generator: torch.Generator):
        h = self.core(state, action)
        logits = self.prior(h).reshape(-1, self.config.stoch, self.config.classes)
        probabilities = categorical_probabilities(logits, self.config.unimix)
        return {
            "h": h,
            "z": categorical_sample(probabilities, generator, straight_through=False),
        }


class Dreamer(nn.Module):
    bins: Tensor
    slow_updates: Tensor

    def __init__(self, config: DreamerConfig):
        super().__init__()
        self.config = config
        self.encoder = hidden_mlp(config.observation_dim, config.units, 3)
        self.rssm = RSSM(config)
        feature_dim = config.deter + config.stoch * config.classes
        self.decoder = head(feature_dim, config.observation_dim, config.units, 3)
        self.reward = head(feature_dim, config.bins, config.units, 1, 0.0)
        self.continuation = head(feature_dim, 1, config.units, 1)
        self.actor = head(feature_dim, config.num_actions, config.units, 3, 0.01)
        self.critic = head(feature_dim, config.bins, config.units, 3, 0.0)
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.return_scale = ReturnScale()
        self.register_buffer("bins", symexp_bins(config.bins))
        self.register_buffer("slow_updates", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def features(state):
        return torch.cat((state["h"], state["z"].flatten(-2)), -1)

    def observe(self, batch, generator: torch.Generator):
        tokens = self.encoder(symlog(batch["observation"]))
        state = self.rssm.initial(tokens.shape[0])
        history = {key: [] for key in ("h", "z", "posterior", "prior")}
        for time in range(tokens.shape[1]):
            state, posterior, prior = self.rssm.observe_step(
                state,
                tokens[:, time],
                batch["previous_action"][:, time],
                batch["is_first"][:, time],
                generator,
            )
            for key, value in (
                ("h", state["h"]),
                ("z", state["z"]),
                ("posterior", posterior),
                ("prior", prior),
            ):
                history[key].append(value)
        result = {key: torch.stack(value, 1) for key, value in history.items()}
        result["features"] = self.features(result)
        return result

    @torch.no_grad()
    def imagine(self, observed, valid: Tensor, generator: torch.Generator):
        # Reproduce official all-position starts, including true terminals.
        # Predicted start continuation appears in cumulative training weights.
        state = {
            key: observed[key]
            .detach()
            .reshape(-1, *observed[key].shape[2:])[valid.flatten()]
            for key in ("h", "z")
        }
        features, actions = [self.features(state)], []
        for _ in range(self.config.imag_length):
            probabilities = categorical_probabilities(
                self.actor(features[-1]), self.config.actor_unimix
            )
            action = categorical_sample(
                probabilities, generator, straight_through=False
            )
            actions.append(action.argmax(-1))
            state = self.rssm.imagine_step(state, action, generator)
            features.append(self.features(state))
        return {
            "features": torch.stack(features, 1),
            "actions": torch.stack(actions, 1),
        }

    @torch.no_grad()
    def update_slow(self):
        for target, source in zip(
            self.slow_critic.parameters(), self.critic.parameters(), strict=True
        ):
            target.lerp_(source, self.config.slow_rate)
        self.slow_updates.add_(1)

    @torch.no_grad()
    def action(
        self,
        observation,
        state,
        previous_action: Tensor,
        is_first: bool,
        generator: torch.Generator,
    ):
        observation = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        state, _, _ = self.rssm.observe_step(
            state,
            self.encoder(symlog(observation)),
            previous_action,
            torch.tensor([is_first]),
            generator,
        )
        probabilities = categorical_probabilities(
            self.actor(self.features(state)), self.config.actor_unimix
        )
        action = categorical_sample(probabilities, generator, straight_through=False)
        return int(action.argmax(-1).item()), state, action
