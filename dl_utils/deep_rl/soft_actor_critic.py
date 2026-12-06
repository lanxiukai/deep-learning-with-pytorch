"""Replay-based soft actor-critic with twin target critics."""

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

    # D = observation_dim, A = action_dim, B = replay batch size.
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
        actor_bias=True,
        input_scale: ObservationScale = 1.0,
    ):
        # gamma discounts the bootstrap. tau controls the target critics' EMA.
        self.gamma, self.tau = gamma, tau
        self.temperature = float(temperature)  # Fixed entropy coefficient alpha_ent.
        # Action bounds (A,) each. Actor and critics share observation scaling.
        self.actor = SquashedGaussianActor(
            observation_dim,
            action_low,
            action_high,
            hidden_dim,
            bias=actor_bias,
            input_scale=input_scale,
        )
        # Two independently initialized online critics.
        self.critics = nn.ModuleList(
            ContinuousQ(
                observation_dim, len(action_low), hidden_dim, input_scale=input_scale
            )
            for _ in range(2)
        )
        # Two frozen copies for TD targets.
        self.target_critics = make_target(self.critics)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=critic_lr
        )
        self.critic_batches = 0  # One count per batch, updating both critics.
        self.actor_updates = 0  # One actor optimizer step per batch.

    def _sample_soft_value(self, states, critics):
        """Estimate the soft state value V with one action from the current actor."""
        # One action and one joint log density per input state (N, D).
        actions, log_prob = self.actor.sample(states)  # (N, A), (N, 1)
        q1, q2 = critics  # Online critics for actor training, EMA critics for targets.
        # Per-observation minimum of the two critic estimates (N, 1).
        minimum_q = torch.minimum(q1(states, actions), q2(states, actions))
        return minimum_q - self.temperature * log_prob  # (N, 1)

    @torch.no_grad()
    def bellman_targets(self, batch):
        """Build one soft TD target per replay transition."""
        targets = batch["rewards"].clone()  # (B, 1), the full target for terminal rows
        # Time-limit truncation still bootstraps from the observed successor.
        continues = ~batch["terminated"].squeeze(-1).bool()  # (B,) bootstrap mask
        if continues.any():
            next_obs = batch["next_obs"][continues]  # (K, D), K = rows to bootstrap
            # y = reward + gamma * soft value at the successor, for these rows.
            targets[continues] += self.gamma * self._sample_soft_value(
                next_obs, self.target_critics
            )
        return targets  # (B, 1)

    def update(self, batch):
        """Update both critics, the actor and the target critics on one replay batch."""
        # Both critics fit the same fixed TD targets (B, 1).
        targets = self.bellman_targets(batch)
        states = batch["obs"]  # (B, D)
        # Executed actions (B, A). One scalar half-MSE per critic over the batch.
        critic_losses = [
            0.5 * (critic(states, batch["actions"]) - targets).square().mean()
            for critic in self.critics
        ]
        self.critic_optimizer.zero_grad()
        # Sum the two losses to retain each critic's own batch gradient.
        torch.stack(critic_losses).sum().backward()
        self.critic_optimizer.step()
        self.critic_batches += 1

        # Score fresh policy actions at the same states with the updated critics.
        actor_loss = -self._sample_soft_value(states, self.critics).mean()
        self.actor_optimizer.zero_grad()
        # Differentiate through the critic action inputs into the actor parameters.
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        self.actor_optimizer.step()
        self.actor_updates += 1

        # One soft update per target critic after both optimizer steps.
        polyak_update(self.critics, self.target_critics, self.tau)
