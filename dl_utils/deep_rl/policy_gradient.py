"""Rollout collection and policy gradient updates for on-policy lessons."""

import numpy as np
import torch

from dl_utils.classical_rl.tabular_updates import discounted_returns
from dl_utils.deep_rl.targets import gae, ppo_clipped_objective, ppo_unclipped_objective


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
    # Score the same sampled actions after the last epoch with both objectives.
    # This diagnostic keeps the rollout's old probabilities and GAE weights frozen.
    with torch.no_grad():
        final_log_prob = actor.distribution(batch["obs"]).log_prob(batch["actions"])[
            :, None
        ]
        unclipped = ppo_unclipped_objective(final_log_prob, old_log_prob, advantage)
        clipped = ppo_clipped_objective(
            final_log_prob, old_log_prob, advantage, clip_ratio
        )
    batches.append(
        {
            **{k: v.numpy() for k, v in batch.items()},
            "raw_advantage": raw_advantage.numpy(),
            "actor_advantage": advantage.numpy(),
            "returns": returns.numpy(),
            "old_log_prob_snapshot": old_log_prob.numpy(),
            "post_update_log_prob": final_log_prob.numpy(),
            "post_update_unclipped_surrogate": unclipped.numpy(),
            "post_update_clipped_surrogate": clipped.numpy(),
        }
    )
    counters["rollouts"] += 1
    return env, observation
