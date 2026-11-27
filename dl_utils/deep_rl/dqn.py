"""Collect real transitions and train DQN or Double DQN from uniform replay."""

import copy

import numpy as np
import torch


@torch.no_grad()
def dqn_bootstrap(online_next, target_next, *, double):
    """Evaluate with the target network. Double DQN selects actions with the online network."""
    if double:
        chosen = online_next.argmax(dim=-1, keepdim=True)
        return target_next.gather(-1, chosen)
    return target_next.max(dim=-1, keepdim=True).values


def make_target(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def hard_update(target, source):
    target.load_state_dict(source.state_dict())


def train_dqn_phase(
    factory,
    online,
    target,
    optimizer,
    replay,
    rngs,
    counters,
    *,
    double,
    seed,
    steps,
    batch_size,
    gamma,
    warmup,
    update_every,
    target_interval,
    epsilon_decay_steps,
):
    """Train for an exact interaction budget and reset at the phase boundary."""
    env = factory()
    observation = env.reset(seed * 10000 + counters["episodes"])
    rewards, losses = [], []
    for step in range(steps):
        epsilon = max(0.05, 1 - counters["environment_steps"] / epsilon_decay_steps)
        if rngs["actions"].random() < epsilon:
            action = int(rngs["actions"].integers(env.num_actions))
        else:
            with torch.no_grad():
                q = online(torch.as_tensor(observation)[None])[0].numpy()
            action = int(rngs["actions"].choice(np.flatnonzero(q == q.max())))
        successor, reward, terminated, truncated, _ = env.step(action)
        if step + 1 == steps and not terminated:
            truncated = True
        replay.add(observation, action, reward, successor, terminated, truncated)
        rewards.append(reward)
        counters["environment_steps"] += 1
        if len(replay) >= warmup and counters["environment_steps"] % update_every == 0:
            batch = replay.sample(batch_size, rngs["replay"])
            with torch.no_grad():
                next_value = dqn_bootstrap(
                    online(batch["next_obs"]), target(batch["next_obs"]), double=double
                )
                label = (
                    batch["rewards"] + gamma * (1 - batch["terminated"]) * next_value
                )
            prediction = online(batch["obs"]).gather(1, batch["actions"][:, None])
            loss = 0.5 * (label - prediction).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.detach().item())
            counters["updates"] += 1
            if counters["updates"] % target_interval == 0:
                hard_update(target, online)
                counters["target_copies"] += 1
        observation = successor
        if terminated or truncated:
            counters["episodes"] += 1
            if step + 1 < steps:
                observation = env.reset(seed * 10000 + counters["episodes"])
    return rewards, losses
