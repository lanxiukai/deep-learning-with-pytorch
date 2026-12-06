"""DDPG and TD3 with bounded actions and uniform transition replay."""

from numbers import Integral

import numpy as np
import torch
from torch import nn

from dl_utils.deep_rl.networks import (
    ContinuousQ,
    DeterministicActor,
    make_target,
    polyak_update,
)
from dl_utils.deep_rl.sampling import train_with_replay as _train_with_replay


class DDPG:
    """Fit Q on executed actions, then ascend Q(s, actor(s)) on the same states."""

    critic_count = 1  # Number of online critics, each with a target copy.
    policy_delay = 1  # Critic batches per actor and target network update.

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
        actor_bias=True,
        input_scale=1.0,
    ):
        self.gamma, self.tau = gamma, tau
        self.actor = DeterministicActor(
            observation_dim,
            action_low,
            action_high,
            hidden_dim,
            bias=actor_bias,
            input_scale=input_scale,
        )
        self.critics = nn.ModuleList(
            ContinuousQ(
                observation_dim,
                len(action_low),
                hidden_dim,
                input_scale=input_scale,
            )
            for _ in range(self.critic_count)
        )
        # Copy online networks for TD targets in eval mode with gradients disabled.
        self.target_actor = make_target(self.actor)
        self.target_critics = make_target(self.critics)  # One target per online critic.
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=critic_lr,
        )
        self.critic_batches = 0
        self.actor_updates = 0

    def _next_q(self, next_obs):
        return self.target_critics[0](next_obs, self.target_actor(next_obs))

    @torch.no_grad()
    def bellman_targets(self, batch):
        targets = batch["rewards"].clone()
        # A time-limit transition retains its actual successor and bootstraps.
        continues = ~batch["terminated"].squeeze(-1).bool()
        if continues.any():
            targets[continues] += self.gamma * self._next_q(
                batch["next_obs"][continues]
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

        if self.critic_batches % self.policy_delay == 0:
            # Differentiate through the updated first critic's action input.
            actor_loss = -self.critics[0](states, self.actor(states)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward(inputs=tuple(self.actor.parameters()))
            self.actor_optimizer.step()
            polyak_update(self.actor, self.target_actor, self.tau)
            polyak_update(self.critics, self.target_critics, self.tau)
            self.actor_updates += 1


class TD3(DDPG):
    """Use twin critics, smooth the target action, and delay actor and target updates."""

    critic_count = 2

    def __init__(
        self,
        observation_dim,
        action_low,
        action_high,
        *,
        policy_delay=2,
        target_noise_std=0.2,
        noise_clip=0.5,
        **ddpg_options,
    ):
        if not isinstance(policy_delay, Integral) or policy_delay < 1:
            raise ValueError("policy_delay must be a positive number of critic batches")
        super().__init__(observation_dim, action_low, action_high, **ddpg_options)
        self.policy_delay = policy_delay
        self.target_noise_std, self.noise_clip = target_noise_std, noise_clip

    def _next_q(self, next_obs):
        # B = number of successor observations, D = observation_dim, A = action_dim.
        actions = self.target_actor(next_obs)  # (B, D) -> (B, A)
        # Gaussian noise (B, A) with std target_noise_std before clipping.
        noise = (self.target_noise_std * torch.randn_like(actions)).clamp(
            -self.noise_clip, self.noise_clip
        )
        # Clip noisy actions (B, A) to the per-component action bounds (A,).
        actions = (actions + noise).clamp(
            self.target_actor.action_low, self.target_actor.action_high
        )
        q1, q2 = self.target_critics
        # Both critics evaluate the same actions. Take the minimum per sample.
        return torch.minimum(q1(next_obs, actions), q2(next_obs, actions))  # (B, 1)


def train_with_replay(
    env,
    agent: DDPG,
    *,
    seed,
    steps,
    batch_size,
    replay_capacity,
    exploration_std,
    on_step=None,
):
    """Train with clipped Gaussian exploration and return the final online actor."""
    exploration_rng = np.random.default_rng(seed + 1000)

    def explore(obs):
        policy_action = agent.actor.deterministic_action(obs)
        noise = exploration_rng.normal(0, exploration_std, size=policy_action.shape)
        return np.clip(policy_action + noise, env.action_low, env.action_high).astype(
            np.float32
        )

    return _train_with_replay(
        env,
        agent,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        replay_capacity=replay_capacity,
        action_fn=explore,
        on_step=on_step,
    )
