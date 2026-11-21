"""Continuous replay-based updates and goal-conditioned episode training."""

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.deep_rl.goal_env import GoalReach
from dl_utils.deep_rl.targets import (
    frozen_parameters,
    sac_bootstrap,
    soft_update,
    td3_smoothed_action,
)


def train_continuous_step(
    env,
    observation,
    method,
    actor,
    critic,
    target_critic,
    models,
    optimizers,
    replay,
    behavior_rng,
    replay_rng,
    counters,
    transitions,
    losses,
    low,
    high,
    scale,
    target_entropy,
    task,
    factory,
    seed,
    *,
    batch_size,
    behavior_noise,
    gamma,
    policy_delay,
    real_steps,
    resume_steps,
    target_noise,
    target_noise_clip,
    tau,
    warmup,
):
    """Take one environment step and apply the scheduled continuous-control updates."""
    if counters["environment_steps"] < warmup:
        action = behavior_rng.uniform(task.action_low, task.action_high).astype(
            np.float32
        )
    else:
        with torch.no_grad():
            tensor_obs = torch.as_tensor(observation)[None]
            action = (
                actor.sample(tensor_obs)[0][0].numpy()
                if method == "sac"
                else actor(tensor_obs)[0].numpy()
            )
        if method != "sac":
            action = (
                action + behavior_rng.normal(size=2) * behavior_noise * scale.numpy()
            )
        action = np.clip(action, task.action_low, task.action_high).astype(np.float32)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    environment_truncated = truncated
    reset_boundary = counters["environment_steps"] + 1 in (
        real_steps,
        real_steps + resume_steps,
    )
    collector_cutoff = reset_boundary and not (terminated or environment_truncated)
    truncated = environment_truncated or collector_cutoff
    counters["collector_cutoffs"] += int(collector_cutoff)
    replay.add(observation, action, reward, next_obs, terminated, truncated)
    for key, item in zip(
        transitions,
        (
            observation.copy(),
            action.copy(),
            reward,
            next_obs.copy(),
            terminated,
            truncated,
            environment_truncated,
            collector_cutoff,
        ),
    ):
        transitions[key].append(item)
    counters["environment_steps"] += 1
    if len(replay) >= warmup:
        batch = replay.sample(batch_size, replay_rng)
        with torch.no_grad():
            if method == "sac":
                next_action, next_log_prob = actor.sample(batch["next_obs"])
                target_q1, target_q2 = target_critic(batch["next_obs"], next_action)
                next_value = sac_bootstrap(
                    target_q1,
                    target_q2,
                    next_log_prob,
                    models["temperature"](),
                )
            else:
                next_action = models["target_actor"](batch["next_obs"])
                if method == "td3":
                    # Target noise is independent of behavior exploration.
                    next_action = td3_smoothed_action(
                        next_action,
                        torch.randn_like(next_action) * target_noise,
                        scale,
                        low,
                        high,
                        target_noise_clip,
                    )
                    target_q1, target_q2 = target_critic(batch["next_obs"], next_action)
                    next_value = torch.minimum(target_q1, target_q2)
                else:
                    next_value = target_critic(batch["next_obs"], next_action)
            target = batch["rewards"] + gamma * (1 - batch["terminated"]) * next_value
        if method == "ddpg":
            prediction = critic(batch["obs"], batch["actions"])
            critic_loss = 0.5 * (prediction - target).square().mean()
        else:
            prediction1, prediction2 = critic(batch["obs"], batch["actions"])
            critic_loss = (
                0.5
                * (
                    (prediction1 - target).square() + (prediction2 - target).square()
                ).mean()
            )
        optimizers["critic"].zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        optimizers["critic"].step()
        counters["updates"] += 1
        actor_loss_value, alpha_value = 0.0, 0.0
        log_prob = None
        if method != "td3" or counters["updates"] % policy_delay == 0:
            with frozen_parameters(critic):
                if method == "sac":
                    policy_action, log_prob = actor.sample(batch["obs"])
                    q1, q2 = critic(batch["obs"], policy_action)
                    actor_loss = (
                        models["temperature"]().detach() * log_prob
                        - torch.minimum(q1, q2)
                    ).mean()
                else:
                    policy_action = actor(batch["obs"])
                    policy_value = (
                        critic(batch["obs"], policy_action)
                        if method == "ddpg"
                        else critic.q1(batch["obs"], policy_action)
                    )
                    actor_loss = -policy_value.mean()
                optimizers["actor"].zero_grad()
                actor_loss.backward()
                optimizers["actor"].step()
            counters["actor_updates"] += 1
            actor_loss_value = float(actor_loss.detach())
            if method == "sac":
                assert log_prob is not None
                # This detached logp came from the pre-actor-update sample.
                alpha_loss = -(
                    models["temperature"]() * (log_prob.detach() + target_entropy)
                ).mean()
                optimizers["temperature"].zero_grad()
                alpha_loss.backward()
                optimizers["temperature"].step()
                counters["temperature_updates"] += 1
                alpha_value = float(models["temperature"]().detach())
            else:
                soft_update(models["target_actor"], actor, tau)
            soft_update(target_critic, critic, tau)
            counters["target_updates"] += 1
        losses.append([float(critic_loss.detach()), actor_loss_value, alpha_value])
    observation = next_obs
    if terminated or environment_truncated:
        counters["episodes"] += 1
    if (terminated or truncated) and not reset_boundary:
        env = factory()
        observation = env.reset(seed * 100000 + counters["resets"])
        counters["resets"] += 1
    return env, observation


def train_goal_episode(
    models,
    optimizers,
    replay,
    rngs,
    counters,
    history,
    training_episodes,
    replay_k,
    seed,
    *,
    batch_size,
    behavior_noise,
    gamma,
    policy_delay,
    prefill_steps,
    target_noise,
    target_noise_clip,
    task,
    tau,
):
    """Collect a goal-conditioned episode and apply delayed TD3 and replay updates."""
    env = GoalReach(task)
    observation = env.reset(seed * 1_000_000 + counters["episodes"])
    original_goal = env.desired_goal.copy()
    states = [env.state.copy()]
    actions, rewards, failures, cutoffs = [], [], [], []
    ended, pending_updates, ever_success = False, 0, False
    while not ended:
        if counters["real_steps"] < prefill_steps:
            action = (
                rngs["warmup"]
                .uniform(env.action_low, env.action_high)
                .astype(np.float32)
            )
        else:
            with torch.no_grad():
                action = models["actor"](torch.as_tensor(observation)[None])[0].numpy()
            action = np.clip(
                action
                + rngs["behavior"].normal(0, behavior_noise, size=1)
                * (env.action_high - env.action_low)
                / 2,
                env.action_low,
                env.action_high,
            ).astype(np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        states.append(env.state.copy())
        actions.append(action.copy())
        rewards.append(reward)
        failures.append(info["physical_failure"])
        cutoffs.append(truncated)
        counters["real_steps"] += 1
        pending_updates += int(counters["real_steps"] > prefill_steps)
        ever_success = ever_success or info["success"]
        ended = terminated or truncated
    replay.add_episode(states, actions, original_goal, rewards, failures, cutoffs)
    counters["episodes"] += 1
    training_episodes.append(
        {
            "real_steps": counters["real_steps"],
            "return": sum(rewards),
            "ever_success": ever_success,
            "length": len(actions),
            "goal": original_goal.tolist(),
        }
    )
    for _ in range(pending_updates):
        batch = replay.sample(
            batch_size, rngs["replay"], rngs["relabel"], replay_k=replay_k
        )
        # The same replacement goal is present in both observations.
        # Only real terminal flags suppress the TD3 bootstrap.
        with torch.no_grad():
            next_action = models["actor_target"](batch["next_obs"])
            normalized_noise = torch.as_tensor(
                rngs["target_noise"].normal(
                    0, target_noise, size=batch["actions"].shape
                ),
                dtype=torch.float32,
            )
            next_action = td3_smoothed_action(
                next_action,
                normalized_noise,
                models["actor_target"].action_scale,
                torch.as_tensor(env.action_low),
                torch.as_tensor(env.action_high),
                target_noise_clip,
            )
            target1, target2 = models["critic_target"](batch["next_obs"], next_action)
            target = batch["rewards"] + gamma * (
                1 - batch["terminated"]
            ) * torch.minimum(target1, target2)
        q1, q2 = models["critic"](batch["obs"], batch["actions"])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        optimizers["critic"].zero_grad(set_to_none=True)
        critic_loss.backward()
        optimizers["critic"].step()
        optimizers["critic"].zero_grad(set_to_none=True)
        counters["updates"] += 1
        if counters["automatic_resume_done"]:
            counters["resumed_updates"] += 1
        actor_loss_value = None
        if counters["updates"] % policy_delay == 0:
            # Freeze critic parameters while retaining dQ/da.
            with frozen_parameters(models["critic"]):
                actor_loss = (
                    -models["critic"]
                    .q1(batch["obs"], models["actor"](batch["obs"]))
                    .mean()
                )
                optimizers["actor"].zero_grad(set_to_none=True)
                actor_loss.backward()
                optimizers["actor"].step()
            soft_update(models["actor_target"], models["actor"], tau)
            soft_update(models["critic_target"], models["critic"], tau)
            counters["actor_updates"] += 1
            counters["target_updates"] += 1
            actor_loss_value = actor_loss.detach().item()
        her_count = int(batch["relabeled"].sum())
        counters["her_samples"] += her_count
        counters["original_goal_samples"] += batch_size - her_count
        history.append(
            {
                "real_steps": counters["real_steps"],
                "update": counters["updates"],
                "critic_loss": critic_loss.detach().item(),
                "actor_loss": actor_loss_value,
                "mean_q": q1.detach().mean().item(),
                "her_samples": her_count,
            }
        )
