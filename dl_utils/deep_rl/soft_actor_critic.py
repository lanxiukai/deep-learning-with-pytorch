"""Replay-based soft actor-critic with twin target critics."""

import math

import torch
from torch import nn

from dl_utils.deep_rl.networks import (
    ContinuousQ,
    ObservationScale,
    SquashedGaussianActor,
    make_target,
    polyak_update,
)


class SAC:
    """Fit soft Q values and optimize a stochastic actor with an entropy bonus."""

    def __init__(
        self,
        observation_dim,
        action_low,
        action_high,
        *,
        hidden_dim,
        actor_lr,
        critic_lr,
        gamma,
        tau,
        temperature=0.2,
        target_entropy=None,
        temperature_lr=3e-4,
        actor_bias=True,
        input_scale: ObservationScale = 1.0,
    ):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if target_entropy is not None:
            if not math.isfinite(target_entropy):
                raise ValueError("target_entropy must be finite")
            if not math.isfinite(temperature_lr) or temperature_lr <= 0:
                raise ValueError("temperature_lr must be finite and positive")
        self.gamma, self.tau = gamma, tau
        self.temperature = float(temperature)
        self.target_entropy, self.temperature_lr = target_entropy, temperature_lr
        self.actor = SquashedGaussianActor(
            observation_dim,
            action_low,
            action_high,
            hidden_dim,
            bias=actor_bias,
            input_scale=input_scale,
        )
        self.critics = nn.ModuleList(
            ContinuousQ(
                observation_dim, len(action_low), hidden_dim, input_scale=input_scale
            )
            for _ in range(2)
        )
        self.target_critics = make_target(self.critics)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=critic_lr
        )
        self.critic_batches = 0
        self.actor_updates = 0

    def _sample_soft_value(self, states, critics):
        """Estimate the soft state value V with one action from the current actor."""
        actions, log_prob = self.actor.sample(states)
        q1, q2 = critics
        minimum_q = torch.minimum(q1(states, actions), q2(states, actions))
        return minimum_q - self.temperature * log_prob

    @torch.no_grad()
    def bellman_targets(self, batch):
        targets = batch["rewards"].clone()
        # Time-limit truncation still bootstraps from the observed successor.
        continues = ~batch["terminated"].squeeze(-1).bool()
        if continues.any():
            next_obs = batch["next_obs"][continues]
            targets[continues] += self.gamma * self._sample_soft_value(
                next_obs, self.target_critics
            )
        return targets

    def update(self, batch):
        targets = self.bellman_targets(batch)
        states = batch["obs"]
        critic_losses = [
            0.5 * (critic(states, batch["actions"]) - targets).square().mean()
            for critic in self.critics
        ]
        self.critic_optimizer.zero_grad()
        torch.stack(critic_losses).sum().backward()
        self.critic_optimizer.step()
        self.critic_batches += 1

        actor_loss = -self._sample_soft_value(states, self.critics).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        self.actor_optimizer.step()
        self.actor_updates += 1

        if self.target_entropy is not None:
            with torch.no_grad():
                _, log_prob = self.actor.sample(states)
                entropy_error = -log_prob.mean().item() - self.target_entropy
            self.temperature = max(
                0.0, self.temperature - self.temperature_lr * entropy_error
            )

        polyak_update(self.critics, self.target_critics, self.tau)
