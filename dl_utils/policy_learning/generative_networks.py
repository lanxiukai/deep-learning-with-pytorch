"""Small conditional policy networks; algorithms and loss weights stay in entries."""

import math

import torch
from torch import nn

from dl_utils.deep_rl.networks import TwinQ as SharedTwinQ
from dl_utils.deep_rl.networks import mlp
from dl_utils.deep_rl.targets import make_target


class GaussianBC(nn.Module):
    """Fixed diagonal Gaussian likelihood, bounded mean, explicit block shape."""

    def __init__(self, condition_dim, output_shape, width=64):
        super().__init__()
        self.output_shape = tuple(output_shape)
        self.net = mlp(condition_dim, math.prod(output_shape), width)

    def forward(self, observations):
        return (
            self.net(observations.flatten(1))
            .tanh()
            .reshape(len(observations), *self.output_shape)
        )


class FlowTeacher(nn.Module):
    def __init__(self, observation_dim, action_dim, width=64):
        super().__init__()
        self.net = mlp(observation_dim + action_dim + 1, action_dim, width)

    def forward(self, observations, actions, time):
        return self.net(torch.cat((observations, actions, time), dim=-1))


class OneStepActor(nn.Module):
    """Raw unbounded student; callers clip only Q/execution inputs."""

    def __init__(self, observation_dim, action_dim, width=64):
        super().__init__()
        self.net = mlp(observation_dim + action_dim, action_dim, width)

    def forward(self, observations, noise):
        return self.net(torch.cat((observations, noise), dim=-1))


class TwinQ(nn.Module):
    def __init__(self, observation_dim, action_dim, width=64):
        super().__init__()
        pair = SharedTwinQ(observation_dim, action_dim, width)
        self.q1, self.q2 = pair.q1, pair.q2

    def forward(self, observations, actions):
        return torch.cat(
            (self.q1(observations, actions), self.q2(observations, actions)), dim=-1
        )


class ConditionalResidual1D(nn.Module):
    def __init__(self, input_channels, output_channels, condition_dim):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, 3, padding=1),
            nn.GroupNorm(4, output_channels),
            nn.SiLU(),
        )
        self.second = nn.Sequential(
            nn.Conv1d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(4, output_channels),
            nn.SiLU(),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(condition_dim, 2 * output_channels)
        )
        self.skip = (
            nn.Conv1d(input_channels, output_channels, 1)
            if input_channels != output_channels
            else nn.Identity()
        )

    def forward(self, inputs, condition):
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        hidden = self.first(inputs) * (1 + scale[..., None]) + shift[..., None]
        return self.second(hidden) + self.skip(inputs)


class TemporalUNet(nn.Module):
    """Time-axis U-Net with down/up sampling, skips and FiLM in every block."""

    frequencies: torch.Tensor

    def __init__(self, observation_dim, action_dim, observation_horizon, width=16):
        super().__init__()
        self.register_buffer(
            "frequencies", torch.exp(torch.linspace(0, -math.log(10000), 8))
        )
        self.observation_encoder = mlp(
            observation_dim * observation_horizon, width * 2, width * 2
        )
        self.time_encoder = mlp(16, width * 2, width * 2)
        self.encoder = ConditionalResidual1D(action_dim, width, width * 4)
        self.downsample = nn.Conv1d(width, width * 2, 4, stride=2, padding=1)
        self.middle = ConditionalResidual1D(width * 2, width * 2, width * 4)
        self.upsample = nn.ConvTranspose1d(width * 2, width, 4, stride=2, padding=1)
        self.decoder = ConditionalResidual1D(width * 2, width, width * 4)
        self.output = nn.Conv1d(width, action_dim, 1)

    def encode_observations(self, observations):
        return self.observation_encoder(observations.flatten(1))

    def encode_condition(self, observations, timestep, *, encoded=False):
        phase = timestep.float()[:, None] * self.frequencies[None]
        observation_features = (
            observations if encoded else self.encode_observations(observations)
        )
        return torch.cat(
            (
                observation_features,
                self.time_encoder(torch.cat((phase.sin(), phase.cos()), dim=-1)),
            ),
            dim=-1,
        )

    def forward(self, actions, timestep, observations, *, encoded=False):
        condition = self.encode_condition(observations, timestep, encoded=encoded)
        skip = self.encoder(actions.transpose(1, 2), condition)
        hidden = self.middle(self.downsample(skip), condition)
        hidden = self.upsample(hidden)
        return self.output(
            self.decoder(torch.cat((hidden, skip), dim=1), condition)
        ).transpose(1, 2)


def diffusion_models(recipe):
    if recipe["method"] == "diffusion_policy":
        model = TemporalUNet(
            recipe["observation_dim"],
            recipe["action_dim"],
            recipe["observation_horizon"],
            recipe["width"],
        )
    else:
        model = GaussianBC(
            recipe["observation_dim"] * recipe["observation_horizon"],
            (recipe["prediction_horizon"], recipe["action_dim"]),
            recipe["width"],
        )
    return {"policy": model}


def fql_models(recipe):
    dims = recipe["observation_dim"], recipe["action_dim"], recipe["width"]
    if recipe["method"] == "gaussian_bc":
        return {"policy": GaussianBC(dims[0], (dims[1],), dims[2])}
    if recipe["method"] == "flow_bc":
        return {"teacher": FlowTeacher(*dims)}
    critic = TwinQ(*dims)
    return {
        "teacher": FlowTeacher(*dims),
        "student": OneStepActor(*dims),
        "critic": critic,
        "target_critic": make_target(critic),
    }
