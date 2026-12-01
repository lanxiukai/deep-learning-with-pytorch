"""Collect real transitions and train DQN from uniform replay."""

import copy

import numpy as np
import torch


@torch.no_grad()
def dqn_targets(target, batch, gamma):
    """Compute one-step Bellman targets and bootstrap at truncation."""
    # target = target Q network with weights copied periodically from online.
    # next_obs (B, D) -> target Q values (B, A) -> max over actions (B, 1).
    next_value = target(batch["next_obs"]).max(dim=-1, keepdim=True).values
    # rewards and terminated (B, 1), gamma scalar.
    # Bootstrap when terminated = 0, including truncation alone.
    return batch["rewards"] + gamma * (1 - batch["terminated"]) * next_value  # (B, 1)


def make_target(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


def _sample_epsilon_greedy_action(online, obs, num_actions, epsilon, rng):
    """Sample one action from the online epsilon-greedy policy."""
    if rng.random() < epsilon:
        return int(rng.integers(num_actions))  # Uniform exploration.

    with torch.no_grad():
        # obs (D,) -> (1, D), Q values (1, A) -> (A,).
        q = online(torch.as_tensor(obs)[None])[0].numpy()
    # Break ties uniformly among actions with maximal Q.
    return int(rng.choice(np.flatnonzero(q == q.max())))


def _update_online(online, target, optimizer, batch, gamma):
    """Update the online Q network from one replay batch and return the loss."""
    # B = batch size. One TD target per transition (B, 1).
    label = dqn_targets(target, batch, gamma)

    # obs (B, D) -> Q values (B, A). Expand actions (B,) to (B, 1)
    # to gather the recorded actions' Q values (B, 1).
    prediction = online(batch["obs"]).gather(1, batch["actions"][:, None])
    loss = 0.5 * (label - prediction).square().mean()  # Half MSE (scalar).

    # Backpropagate through online and cap its total gradient norm.
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
    optimizer.step()
    return loss.detach().item()


def train_dqn_phase(
    factory,
    online,
    target,
    optimizer,
    replay,
    rngs,
    counters,
    *,
    seed,
    steps,
    batch_size,
    gamma,
    warmup,
    update_every,
    target_interval,
    epsilon_decay_steps,
):
    """Train for an exact step budget and record completed environment episodes."""
    env = factory()
    # Continue the reset seed sequence across completed episodes and phase cutoffs.
    episode_seed = seed * 10000 + counters["episodes"] + counters["collector_cutoffs"]
    obs = env.reset(episode_seed)  # (D,)

    episode_return = 0.0  # Running, undiscounted sum of rewards.
    # One undiscounted return per completed episode and one scalar loss per update.
    episode_returns, losses = [], []

    for step in range(steps):
        # Linear epsilon decay by cumulative environment steps, with a 0.05 floor.
        epsilon = max(0.05, 1 - counters["environment_steps"] / epsilon_decay_steps)
        action = _sample_epsilon_greedy_action(
            online, obs, env.num_actions, epsilon, rngs["actions"]
        )

        # next_obs (D,), reward and ending flags scalar.
        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode_ended = terminated or truncated
        phase_ended = step + 1 == steps
        # The phase budget can cut off an episode that is still running.
        collector_cutoff = phase_ended and not episode_ended

        # Store next_obs before any reset and mark collector cutoffs as truncations.
        replay.add(
            obs,
            action,
            reward,
            next_obs,
            terminated,
            truncated or collector_cutoff,
        )
        episode_return += reward
        counters["environment_steps"] += 1

        # Require warmup stored transitions and a multiple of update_every env steps.
        if len(replay) >= warmup and counters["environment_steps"] % update_every == 0:
            batch = replay.sample(batch_size, rngs["replay"])  # B = batch_size.
            loss = _update_online(online, target, optimizer, batch, gamma)
            losses.append(loss)
            counters["updates"] += 1

            # Synchronize target every target_interval optimizer updates.
            if counters["updates"] % target_interval == 0:
                target.load_state_dict(online.state_dict())
                counters["target_copies"] += 1

        obs = next_obs
        if episode_ended:
            episode_returns.append(episode_return)
            counters["episodes"] += 1
            if not phase_ended:  # More environment steps in this phase.
                episode_seed += 1
                obs = env.reset(episode_seed)
                episode_return = 0.0
        elif collector_cutoff:
            # Count this partial episode for the next phase's reset seed.
            counters["collector_cutoffs"] += 1

    return episode_returns, losses
