"""Discrete replay-based updates for scalar, quantile, and recurrent Q networks."""

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.deep_rl.distributional import (
    QuantileQ,
    quantile_huber_loss,
    quantile_targets,
)
from dl_utils.deep_rl.environments import CueMemory
from dl_utils.deep_rl.recurrent import (
    RecurrentQ,
    masked_td_loss,
    required_observations,
    sequence_td_targets,
)
from dl_utils.deep_rl.targets import dqn_bootstrap, hard_update


def train_dqn_episode(
    env_factory,
    seed,
    episode,
    flags,
    online,
    target,
    optimizer,
    replay,
    action_rng,
    replay_rng,
    counters,
    returns,
    losses,
    resumed_updates,
    *,
    batch_size,
    epsilon_decay_episodes,
    gamma,
    num_episodes,
    target_interval,
    update_every,
    warmup,
):
    """Collect one DQN episode and apply the scheduled replay updates."""
    env = env_factory()
    observation = env.reset(seed * 10000 + episode)
    score = 0.0
    while True:
        epsilon = max(0.05, 1 - episode / epsilon_decay_episodes)
        with torch.no_grad():
            q_values = online(torch.as_tensor(observation)[None])[0].numpy()
        if action_rng.random() < epsilon:
            action = int(action_rng.integers(3))
        else:
            action = int(action_rng.choice(np.flatnonzero(q_values == q_values.max())))
        next_observation, reward, terminated, truncated, _ = env.step(action)
        replay.add(
            observation,
            action,
            reward,
            next_observation,
            terminated,
            truncated,
        )
        counters["environment_steps"] += 1
        score += reward
        if len(replay) >= warmup and counters["environment_steps"] % update_every == 0:
            beta = min(1.0, 0.4 + 0.6 * episode / num_episodes)
            batch = replay.sample(batch_size, replay_rng, beta=beta)
            with torch.no_grad():
                # DDQN selects with online values, evaluates with target.
                next_value = dqn_bootstrap(
                    online(batch["next_obs"]),
                    target(batch["next_obs"]),
                    double=flags["double"],
                )
                td_target = (
                    batch["rewards"] + gamma * (1 - batch["terminated"]) * next_value
                )
            prediction = online(batch["obs"]).gather(1, batch["actions"][:, None])
            td_error = td_target - prediction
            loss = 0.5 * (batch["weights"] * td_error.square()).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
            optimizer.step()
            counters["updates"] += 1
            resumed_updates += int(episode >= num_episodes)
            if flags["per"]:
                replay.update_priorities(batch["indices"], td_error.detach().numpy())
            if counters["updates"] % target_interval == 0:
                hard_update(target, online)
                counters["target_copies"] += 1
            losses.append(float(loss.detach()))
        observation = next_observation
        if terminated or truncated:
            break
    returns.append(score)
    counters["episodes"] += 1
    return resumed_updates


def action_values(model, observations, method):
    outputs = model(observations)
    return outputs.mean(-1) if method == "qr_dqn" else outputs


def train_quantile_step(
    env,
    observation,
    method,
    online,
    target,
    optimizer,
    replay,
    rngs,
    counters,
    raw,
    losses,
    *,
    auto_restore_step,
    batch_size,
    epsilon_decay_steps,
    gamma,
    kappa,
    real_steps,
    target_interval,
    warmup,
):
    """Collect one transition and update the scalar or quantile DQN head."""
    epsilon = max(0.05, 1 - 0.95 * counters["environment_steps"] / epsilon_decay_steps)
    if rngs["behavior"].random() < epsilon:
        action = int(rngs["behavior"].integers(3))
    else:
        with torch.no_grad():
            action = int(
                action_values(online, torch.as_tensor(observation)[None], method)
                .argmax(-1)
                .item()
            )
    next_observation, reward, terminated, truncated, _ = env.step(action)
    boundary = counters["environment_steps"] + 1 in (
        auto_restore_step,
        real_steps,
    )
    collector_cutoff = boundary and not (terminated or truncated)
    truncated = truncated or collector_cutoff
    replay.add(observation, action, reward, next_observation, terminated, truncated)
    for name, value in (
        ("observations", observation.copy()),
        ("actions", action),
        ("rewards", reward),
        ("next_observations", next_observation.copy()),
        ("terminated", terminated),
        ("truncated", truncated),
        ("collector_cutoff", collector_cutoff),
        ("epsilon", epsilon),
    ):
        raw[name].append(value)
    counters["environment_steps"] += 1
    counters["collector_cutoffs"] += int(collector_cutoff)
    if len(replay) >= warmup:
        batch = replay.sample(batch_size, rngs["replay"])
        if method == "qr_dqn":
            assert isinstance(online, QuantileQ)
            labels = quantile_targets(
                target,
                batch["next_obs"],
                batch["rewards"],
                batch["terminated"],
                gamma,
            )
            prediction = online(batch["obs"])[
                torch.arange(batch_size), batch["actions"]
            ]
            loss = quantile_huber_loss(prediction, labels, online.taus, kappa)
        else:
            with torch.no_grad():
                labels = batch["rewards"].clone()
                live = ~batch["terminated"][:, 0].bool()
                if live.any():
                    labels[live] += (
                        gamma
                        * target(batch["next_obs"][live]).max(-1, keepdim=True).values
                    )
            prediction = online(batch["obs"]).gather(-1, batch["actions"][:, None])
            loss = F.smooth_l1_loss(prediction, labels, beta=kappa)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
        optimizer.step()
        counters["updates"] += 1
        counters["resumed_updates"] += int(
            counters["environment_steps"] > auto_restore_step
        )
        if counters["updates"] % target_interval == 0:
            hard_update(target, online)
            counters["target_copies"] += 1
        losses.append(float(loss.detach()))
    observation = next_observation
    if terminated or truncated:
        counters["collected_segments"] += 1
    return observation, terminated, truncated


def train_recurrent_episode(
    method,
    online,
    target,
    optimizer,
    replay,
    rngs,
    counters,
    returns,
    losses,
    seed,
    *,
    auto_restore_episode,
    batch_episodes,
    delay,
    epsilon_decay_episodes,
    gamma,
    target_interval,
    updates_per_episode,
    warmup_episodes,
):
    """Collect a complete sequence and apply masked recurrent or feedforward TD updates."""
    env = CueMemory(delay)
    observation = env.reset(seed * 100000 + counters["episodes"])
    hidden = None
    if method == "drqn":
        assert isinstance(online, RecurrentQ)
        hidden = online.initial(1)
    observations, actions, rewards, terminals, truncations = (
        [observation.copy()],
        [],
        [],
        [],
        [],
    )
    ended = False
    epsilon = max(0.1, 1 - 0.9 * counters["episodes"] / epsilon_decay_episodes)
    while not ended:
        # Update recurrent state for every observation, including
        # exploratory steps; learner parameters stay fixed here.
        with torch.no_grad():
            if method == "drqn":
                assert isinstance(online, RecurrentQ)
                assert hidden is not None
                values, hidden = online.step(torch.as_tensor(observation)[None], hidden)
            else:
                values = online(torch.as_tensor(observation)[None])
        action = (
            int(rngs["behavior"].integers(2))
            if rngs["behavior"].random() < epsilon
            else int(values.argmax(-1).item())
        )
        observation, reward, terminated, truncated, _ = env.step(action)
        observations.append(observation.copy())
        actions.append(action)
        rewards.append(reward)
        terminals.append(terminated)
        truncations.append(truncated)
        counters["environment_steps"] += 1
        ended = terminated or truncated
    replay.add(observations, actions, rewards, terminals, truncations)
    counters["episodes"] += 1
    returns.append(sum(rewards))
    if len(replay) >= warmup_episodes:
        for _ in range(updates_per_episode):
            batch = replay.sample(batch_episodes, rngs["replay"])
            needed = required_observations(batch)
            if method == "drqn":
                # Separate zero-initialized recurrent histories;
                # no online hidden state is passed to the target head.
                current_values, _ = online(
                    batch["observations"], batch["is_first"], needed
                )
                with torch.no_grad():
                    target_values, _ = target(
                        batch["observations"], batch["is_first"], needed
                    )
            else:
                safe_observations = torch.where(
                    needed[..., None],
                    batch["observations"],
                    torch.zeros_like(batch["observations"]),
                )
                current_values = online(safe_observations)
                with torch.no_grad():
                    target_values = target(safe_observations)
            labels = sequence_td_targets(
                target_values[:, 1:],
                batch["rewards"],
                batch["terminated"],
                batch["loss_mask"],
                gamma,
            )
            prediction = (
                current_values[:, :-1]
                .gather(-1, batch["actions"][..., None])
                .squeeze(-1)
            )
            loss = masked_td_loss(prediction, labels, batch["loss_mask"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
            optimizer.step()
            counters["updates"] += 1
            counters["resumed_updates"] += int(
                counters["episodes"] > auto_restore_episode
            )
            counters["valid_loss_rows"] += int(batch["loss_mask"].sum())
            if counters["updates"] % target_interval == 0:
                hard_update(target, online)
                counters["target_copies"] += 1
            losses.append(float(loss.detach()))
