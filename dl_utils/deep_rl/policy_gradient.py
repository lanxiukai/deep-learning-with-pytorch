"""Rollout collection and policy gradient updates for on-policy lessons."""

import numpy as np
import torch

from dl_utils.deep_rl.targets import gae, ppo_clipped_objective, ppo_unclipped_objective


def train_policy_gradient_episode(
    factory,
    seed,
    episode,
    method,
    actor,
    value,
    optimizers,
    counters,
    returns,
    actor_losses,
    value_losses,
    *,
    gamma,
    value_fit_steps,
):
    """Collect and update one REINFORCE or online actor-critic episode."""
    env = factory()
    obs = env.reset(seed * 10000 + episode)
    observations, actions, rewards = [], [], []
    step = 0
    while True:
        tensor_obs = torch.as_tensor(obs)[None]
        distribution = actor.distribution(tensor_obs)
        action = int(distribution.sample().item())
        next_obs, reward, terminated, truncated, _ = env.step(action)
        if method == "a2c":
            assert value is not None
            prediction = value(tensor_obs)
            with torch.no_grad():
                target = torch.tensor([[reward]]) + gamma * (not terminated) * value(
                    torch.as_tensor(next_obs)[None]
                )
                advantage = target - prediction
            value_loss = 0.5 * (prediction - target).square().mean()
            actor_loss = (
                -(gamma**step)
                * advantage.detach().squeeze()
                * distribution.log_prob(torch.tensor([action])).squeeze()
            )
            optimizers["value"].zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
            optimizers["value"].step()
            optimizers["actor"].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            optimizers["actor"].step()
            counters["updates"] += 1
            counters["actor_updates"] += 1
            counters["value_updates"] += 1
            actor_losses.append(float(actor_loss.detach()))
            value_losses.append(float(value_loss.detach()))
        observations.append(obs.copy())
        actions.append(action)
        rewards.append(reward)
        counters["environment_steps"] += 1
        obs, step = next_obs, step + 1
        if terminated or truncated:
            break
    if method != "a2c":
        # Actor stayed fixed during the complete episode.
        batch_obs = torch.as_tensor(np.asarray(observations))
        targets = np.empty(len(rewards), dtype=np.float32)
        tail = 0.0
        for time_index in range(len(rewards) - 1, -1, -1):
            tail = rewards[time_index] + gamma * tail
            targets[time_index] = tail
        target = torch.as_tensor(targets)[:, None]
        with torch.no_grad():
            old_baseline = (
                torch.zeros_like(target) if value is None else value(batch_obs)
            )
            advantage = target - old_baseline
        log_prob = actor.distribution(batch_obs).log_prob(torch.tensor(actions))[
            :, None
        ]
        time_weights = gamma ** torch.arange(len(rewards), dtype=torch.float32)[:, None]
        actor_loss = -(time_weights * advantage.detach() * log_prob).sum()
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
        counters["updates"] += 1
        counters["actor_updates"] += 1
        actor_losses.append(float(actor_loss.detach()))
        if value is not None:
            for _ in range(value_fit_steps):
                value_loss = 0.5 * (value(batch_obs) - target.detach()).square().mean()
                optimizers["value"].zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
                optimizers["value"].step()
                counters["value_updates"] += 1
                value_losses.append(float(value_loss.detach()))
    returns.append(sum(rewards))
    counters["episodes"] += 1


def train_ppo_rollout(
    env,
    observation,
    factory,
    actor,
    value,
    optimizers,
    shuffle_rng,
    counters,
    batches,
    metrics,
    reward_curve,
    rollout,
    seed,
    variant,
    *,
    clip_ratio,
    entropy_coefficient,
    epochs,
    gamma,
    minibatch_size,
    num_rollouts,
    resume_rollouts,
    rollout_steps,
    trace_decay,
):
    """Collect a rollout and optimize against its frozen PPO targets."""
    storage = {
        key: []
        for key in (
            "obs",
            "actions",
            "next_obs",
            "rewards",
            "terminated",
            "truncated",
            "old_log_prob",
            "old_value",
            "next_value",
            "environment_truncated",
            "collector_cutoff",
        )
    }
    for collection_step in range(rollout_steps):
        with torch.no_grad():
            tensor_obs = torch.as_tensor(observation)[None]
            distribution = actor.distribution(tensor_obs)
            sampled = distribution.sample()
            action = int(sampled.item())
            log_prob = float(distribution.log_prob(sampled).item())
            old_value = float(value(tensor_obs).item())
        next_obs, reward, terminated, truncated, _ = env.step(action)
        environment_truncated = truncated
        reset_boundary = collection_step == rollout_steps - 1 and rollout + 1 in (
            num_rollouts,
            num_rollouts + resume_rollouts,
        )
        collector_cutoff = reset_boundary and not (terminated or environment_truncated)
        truncated = environment_truncated or collector_cutoff
        counters["collector_cutoffs"] += int(collector_cutoff)
        with torch.no_grad():
            next_value = float(value(torch.as_tensor(next_obs)[None]).item())
        for key, item in zip(
            storage,
            (
                observation.copy(),
                action,
                next_obs.copy(),
                reward,
                terminated,
                truncated,
                log_prob,
                old_value,
                next_value,
                environment_truncated,
                collector_cutoff,
            ),
        ):
            storage[key].append(item)
        counters["environment_steps"] += 1
        observation = next_obs
        if (terminated or truncated) and not reset_boundary:
            env = factory()
            observation = env.reset(seed * 100000 + counters["resets"])
            counters["resets"] += 1
    batch = {
        key: torch.as_tensor(
            np.asarray(items),
            dtype=torch.int64 if key == "actions" else torch.float32,
        )
        for key, items in storage.items()
    }
    raw_advantage, returns = gae(
        batch["rewards"][:, None],
        batch["old_value"][:, None],
        batch["next_value"][:, None],
        batch["terminated"][:, None],
        batch["truncated"][:, None],
        gamma,
        trace_decay,
    )
    advantage = (
        (
            (raw_advantage - raw_advantage.mean())
            / (raw_advantage.std(unbiased=False) + 1e-8)
        )
        .detach()
        .clone()
    )
    old_log_prob = batch["old_log_prob"][:, None].detach().clone()
    returns = returns.detach().clone()
    for _ in range(epochs):
        order = shuffle_rng.permutation(rollout_steps)
        for start in range(0, rollout_steps, minibatch_size):
            indices = order[start : start + minibatch_size]
            distribution = actor.distribution(batch["obs"][indices])
            log_prob = distribution.log_prob(batch["actions"][indices])[:, None]
            if variant == "ppo_clip":
                surrogate = ppo_clipped_objective(
                    log_prob,
                    old_log_prob[indices],
                    advantage[indices],
                    clip_ratio,
                )
            else:
                surrogate = ppo_unclipped_objective(
                    log_prob, old_log_prob[indices], advantage[indices]
                )
            entropy = distribution.entropy().mean()
            actor_loss = -surrogate.mean() - entropy_coefficient * entropy
            value_loss = (
                0.5 * (value(batch["obs"][indices]) - returns[indices]).square().mean()
            )
            optimizers["actor"].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizers["actor"].step()
            optimizers["value"].zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
            optimizers["value"].step()
            counters["updates"] += 1
            with torch.no_grad():
                ratio = (log_prob - old_log_prob[indices]).exp()
                active_clip = (
                    ((advantage[indices] > 0) & (ratio > 1 + clip_ratio))
                    | ((advantage[indices] < 0) & (ratio < 1 - clip_ratio))
                ) & (variant == "ppo_clip")
                metrics.append(
                    [
                        float(actor_loss.detach()),
                        float(value_loss.detach()),
                        float((old_log_prob[indices] - log_prob).mean()),
                        float(((ratio - 1).abs() > clip_ratio).float().mean()),
                        float(entropy),
                        float(active_clip.float().mean()),
                    ]
                )
    reward_curve.append(float(batch["rewards"].mean()))
    batches.append(
        {
            **{k: v.numpy() for k, v in batch.items()},
            "raw_advantage": raw_advantage.numpy(),
            "actor_advantage": advantage.numpy(),
            "returns": returns.numpy(),
            "old_log_prob_snapshot": old_log_prob.numpy(),
        }
    )
    counters["rollouts"] += 1
    return env, observation
