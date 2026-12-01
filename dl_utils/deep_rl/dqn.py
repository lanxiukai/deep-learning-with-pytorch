"""Collect real transitions and train DQN from uniform replay."""

import copy

import numpy as np
import torch
from tqdm import trange

from dl_utils.deep_rl.sampling import ReplayBuffer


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
    """Update the online Q network and return the batch loss used for that update."""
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
    return loss.item()


def train_dqn(
    env,
    online,
    *,
    seed,
    steps,
    learning_rate,
    replay_capacity,
    batch_size,
    gamma,
    warmup,
    update_every,
    target_interval,
    epsilon_decay_steps,
    on_step=None,
):
    """Train the online Q network in place and return one TD loss per optimizer update."""
    online.train()
    target = make_target(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=learning_rate)
    replay = ReplayBuffer(replay_capacity, env.observation_dim)
    action_rng = np.random.default_rng(seed + 1000)
    replay_rng = np.random.default_rng(seed + 2000)
    episode_seed = seed * 10000
    obs = env.reset(episode_seed)  # (D,)
    updates = 0
    losses = []

    for step in trange(1, steps + 1, desc="DQN training", unit="step"):
        # Epsilon starts at 1 on the first interaction and decays to a 0.05 floor.
        epsilon = max(0.05, 1 - (step - 1) / epsilon_decay_steps)
        action = _sample_epsilon_greedy_action(
            online, obs, env.num_actions, epsilon, action_rng
        )
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Keep the actual successor for bootstrapping at a time limit.
        replay.add(obs, action, reward, next_obs, terminated)

        if len(replay) >= warmup and step % update_every == 0:
            batch = replay.sample(batch_size, replay_rng)
            losses.append(_update_online(online, target, optimizer, batch, gamma))
            updates += 1
            if updates % target_interval == 0:
                target.load_state_dict(online.state_dict())

        obs = next_obs
        if (terminated or truncated) and step < steps:
            episode_seed += 1
            obs = env.reset(episode_seed)
        if on_step is not None:
            on_step(step)

    return losses
