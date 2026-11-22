"""Collect trajectories and update REINFORCE, one-step AC, and synchronous A2C."""

import numpy as np
import torch

from dl_utils.classical_rl.tabular_updates import discounted_returns


@torch.no_grad()
def collect_fragment(env, observation, actor, max_steps):
    """Collect under one actor snapshot and keep the actual pre-reset successor."""
    states, actions, rewards = [], [], []
    while True:
        distribution = actor.distribution(torch.as_tensor(observation)[None])
        action = int(distribution.sample().item())
        states.append(observation.copy())
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated or len(actions) == max_steps:
            return states, actions, rewards, observation, terminated, truncated


def train_policy_gradient_batch(
    factory,
    episode_seeds,
    method,
    actor,
    value,
    optimizers,
    *,
    gamma,
    rollout_steps,
    value_fit_steps,
):
    """Finish a group of episodes. Each AC update pools one fragment per active environment."""
    max_steps = {
        "reinforce": None,
        "reinforce_baseline": None,
        "ac_one_step": 1,
        "a2c_sync": rollout_steps,
    }[method]
    if max_steps is not None and max_steps < 1:
        raise ValueError("Each AC fragment needs at least one transition.")
    full_episode = max_steps is None
    envs = [factory() for _ in episode_seeds]
    observations = [
        env.reset(seed) for env, seed in zip(envs, episode_seeds, strict=True)
    ]
    lengths = np.zeros(len(envs), dtype=int)
    scores = np.zeros(len(envs))
    active = list(range(len(envs)))
    actor_losses, value_losses = [], []
    while active:
        states, actions, targets, times = [], [], [], []
        continuing = []
        # All workers see the same parameters until the joint optimizer step.
        for i in active:
            obs, chosen, rewards, successor, terminated, truncated = collect_fragment(
                envs[i], observations[i], actor, max_steps
            )
            tail = 0.0
            if full_episode and truncated and not terminated:
                raise ValueError("Full-return REINFORCE requires a complete episode.")
            if not full_episode and not terminated:
                assert value is not None
                with torch.no_grad():
                    tail = value(torch.as_tensor(successor)[None]).item()
            states.extend(obs)
            actions.extend(chosen)
            targets.extend(discounted_returns(rewards, gamma, tail_value=tail))
            times.extend(range(lengths[i], lengths[i] + len(rewards)))
            lengths[i] += len(rewards)
            scores[i] += sum(rewards)
            observations[i] = successor
            if not (terminated or truncated):
                continuing.append(i)
        active = continuing

        batch = torch.as_tensor(np.asarray(states))
        target = torch.as_tensor(targets, dtype=torch.float32)
        with torch.no_grad():
            advantage = target if value is None else target - value(batch).squeeze(-1)
        log_prob = actor.distribution(batch).log_prob(torch.as_tensor(actions))
        losses = -(gamma ** torch.as_tensor(times)) * advantage * log_prob
        actor_loss = losses.sum() / len(envs) if full_episode else losses.mean()
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
        actor_losses.append(actor_loss.detach().item())

        if value is not None:
            for _ in range(value_fit_steps if full_episode else 1):
                value_loss = 0.5 * (value(batch).squeeze(-1) - target).square().mean()
                optimizers["value"].zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
                optimizers["value"].step()
                value_losses.append(value_loss.detach().item())
    return scores, lengths, actor_losses, value_losses
