"""Behavioral-cloning updates and adversarial imitation rollouts."""

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.targets import gae, ppo_clipped_objective
from dl_utils.policy_learning.imitation import discriminator_loss, gail_reward


def train_bc_update(
    dataset,
    policy,
    optimizer,
    rng,
    counters,
    history,
    seen,
    *,
    batch_size,
):
    """Apply one behavior-cloning update to a training-split minibatch."""
    batch = dataset.sample(batch_size, rng, split="train")
    observations = torch.as_tensor(batch["observations"], dtype=torch.float32)
    actions = torch.as_tensor(batch["actions"], dtype=torch.float32)
    loss = -policy.log_prob(observations, actions).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
    optimizer.step()
    counters["updates"] += 1
    counters["actor_updates"] += 1
    seen.update(map(int, batch["episode_ids"]))
    history.append(float(loss.detach()))


def train_gail_rollout(
    env,
    observation,
    dataset,
    actor,
    value,
    discriminator,
    optimizers,
    rng,
    counters,
    discriminator_history,
    proxy_history,
    true_history,
    rollouts,
    seen,
    scale,
    bias,
    seed,
    rollout,
    *,
    batch_size,
    clip_ratio,
    discriminator_steps,
    entropy_coefficient,
    gamma,
    minibatch_size,
    num_rollouts,
    ppo_epochs,
    resume_rollouts,
    rollout_steps,
    trace_decay,
):
    """Collect a rollout and update the discriminator, policy and value networks."""
    storage = {
        key: []
        for key in (
            "observations",
            "actions",
            "next_observations",
            "environment_rewards",
            "terminated",
            "truncated",
            "old_log_prob",
            "old_value",
            "next_value",
            "environment_truncated",
            "collector_cutoff",
        )
    }
    for step in range(rollout_steps):
        with torch.no_grad():
            obs_tensor = torch.tensor(observation)[None]
            action = actor.sample(obs_tensor)[0]
            # Re-evaluate with the SAME inverse-action convention used by PPO.
            old_log_prob = float(actor.log_prob(obs_tensor, action).item())
            old_value = float(value(actor.normalize(obs_tensor)).item())
        next_obs, environment_reward, terminated, environment_truncated, _ = env.step(
            action[0].numpy()
        )
        boundary = step == rollout_steps - 1 and rollout + 1 in (
            num_rollouts,
            num_rollouts + resume_rollouts,
        )
        collector_cutoff = boundary and not (terminated or environment_truncated)
        truncated = environment_truncated or collector_cutoff
        counters["collector_cutoffs"] += int(collector_cutoff)
        with torch.no_grad():
            next_value = float(
                value(actor.normalize(torch.tensor(next_obs)[None])).item()
            )
        for key, item in zip(
            storage,
            (
                observation.copy(),
                action[0].numpy(),
                next_obs.copy(),
                environment_reward,
                terminated,
                truncated,
                old_log_prob,
                old_value,
                next_value,
                environment_truncated,
                collector_cutoff,
            ),
        ):
            storage[key].append(item)
        counters["environment_steps"] += 1
        observation = next_obs
        if (terminated or truncated) and not boundary:
            env = ContinuousControl()
            observation = env.reset(900000 + seed * 10000 + counters["resets"])
            counters["resets"] += 1
    batch = {
        key: torch.tensor(np.asarray(items), dtype=torch.float32)
        for key, items in storage.items()
    }
    for _ in range(discriminator_steps):
        expert = dataset.sample(batch_size, rng, split="train")
        indices = rng.integers(rollout_steps, size=batch_size)
        expert_obs = torch.tensor(expert["observations"])
        expert_actions = torch.tensor(expert["actions"])
        expert_logits = discriminator(
            actor.normalize(expert_obs), (expert_actions - bias) / scale
        )
        policy_logits = discriminator(
            actor.normalize(batch["observations"][indices]),
            (batch["actions"][indices] - bias) / scale,
        )
        d_loss = discriminator_loss(expert_logits, policy_logits)
        optimizers["discriminator"].zero_grad()
        d_loss.backward()
        optimizers["discriminator"].step()
        counters["discriminator_updates"] += 1
        seen.update(map(int, expert["episode_ids"]))
        discriminator_history.append(float(d_loss.detach()))
    with torch.no_grad():
        logits = discriminator(
            actor.normalize(batch["observations"]),
            (batch["actions"] - bias) / scale,
        )
        proxy_reward = gail_reward(logits)
        raw_advantage, returns = gae(
            proxy_reward,
            batch["old_value"][:, None],
            batch["next_value"][:, None],
            batch["terminated"][:, None],
            batch["truncated"][:, None],
            gamma,
            trace_decay,
        )
        advantage = (raw_advantage - raw_advantage.mean()) / (
            raw_advantage.std(unbiased=False) + 1e-8
        )
    old_log_prob = batch["old_log_prob"][:, None].detach().clone()
    for _ in range(ppo_epochs):
        order = rng.permutation(rollout_steps)
        for start in range(0, rollout_steps, minibatch_size):
            indices = order[start : start + minibatch_size]
            log_prob = actor.log_prob(
                batch["observations"][indices], batch["actions"][indices]
            )
            objective = ppo_clipped_objective(
                log_prob, old_log_prob[indices], advantage[indices], clip_ratio
            )
            sampled_log_prob = actor.sample(batch["observations"][indices])[1]
            actor_loss = (
                -objective.mean() + entropy_coefficient * sampled_log_prob.mean()
            )
            value_loss = (
                0.5
                * (
                    value(actor.normalize(batch["observations"][indices]))
                    - returns[indices]
                )
                .square()
                .mean()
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
            counters["actor_updates"] += 1
            counters["value_updates"] += 1
    proxy_history.append(float(proxy_reward.mean()))
    true_history.append(float(batch["environment_rewards"].mean()))
    rollouts.append(
        {
            **{key: tensor.numpy() for key, tensor in batch.items()},
            "discriminator_logits": logits.numpy(),
            "proxy_rewards": proxy_reward.numpy(),
            "advantages_raw": raw_advantage.numpy(),
            "value_targets": returns.numpy(),
        }
    )
    return env, observation
