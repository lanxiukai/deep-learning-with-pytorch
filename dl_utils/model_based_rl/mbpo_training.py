"""Real collection, model rollouts and offline SAC updates for MBPO."""

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.targets import frozen_parameters, soft_update
from dl_utils.model_based_rl.mbpo import add_model_batch
from dl_utils.model_based_rl.mbpo_records import append_transition


def train_mbpo_phase(
    env,
    observation,
    actor,
    critic,
    target_critic,
    temperature,
    dynamics,
    optimizers,
    real_pool,
    model_pool,
    rngs,
    generators,
    counters,
    real_data,
    synthetic,
    diagnostics,
    losses,
    bootstrap_indices,
    task,
    target_entropy,
    branch_length,
    seed,
    boundary,
    *,
    batch_size,
    gamma,
    horizon,
    model_batch_size,
    model_members,
    model_rollout_starts,
    model_updates,
    real_fraction,
    refit_every,
    tau,
    warmup,
    on_steps_complete=None,
):
    """Collect real and model transitions and apply SAC updates through one boundary."""
    while counters["real_steps"] < boundary:
        if counters["real_steps"] < warmup:
            action = (
                rngs["behavior"]
                .uniform(task.action_low, task.action_high)
                .astype(np.float32)
            )
        else:
            with torch.no_grad():
                action = actor.sample(
                    torch.as_tensor(observation)[None],
                    generator=generators["behavior"],
                )[0][0].numpy()
        successor, reward, terminated, environment_truncated, _ = env.step(action)
        cutoff = counters["real_steps"] + 1 == boundary and not (
            terminated or environment_truncated
        )
        truncated = environment_truncated or cutoff
        transition = (
            observation,
            action,
            reward,
            successor,
            terminated,
            truncated,
        )
        real_pool.add(*transition)
        append_transition(
            real_data,
            (
                *transition,
                counters["episodes"],
                environment_truncated,
                cutoff,
            ),
        )
        counters["real_steps"] += 1
        counters["collector_cutoffs"] += int(cutoff)
        if (
            branch_length > 0
            and counters["real_steps"] >= warmup
            and (
                counters["real_steps"] % refit_every == 0
                or counters["real_steps"] == boundary
            )
        ):
            # Dynamics fit ONLY the real pool; synthetic replay never enters these tensors.
            episode_ids = np.asarray(real_data["episode_ids"])
            train_indices = np.flatnonzero(episode_ids % 5 != 0)
            validation_indices = np.flatnonzero(episode_ids % 5 == 0)
            obs = torch.as_tensor(real_pool.data["obs"][: len(real_pool)])
            acts = torch.as_tensor(real_pool.data["actions"][: len(real_pool)])
            next_obs = torch.as_tensor(real_pool.data["next_obs"][: len(real_pool)])
            dynamics.requires_grad_(True).train()
            dynamics.fit_normalization(
                obs[train_indices],
                acts[train_indices],
                next_obs[train_indices],
            )
            for member, network in enumerate(dynamics.members):
                rng = rngs[f"bootstrap{member}"]
                bootstrap = rng.choice(train_indices, len(train_indices), replace=True)
                bootstrap_indices[f"member{member}"] = bootstrap
                for _ in range(model_updates):
                    indices = rng.choice(bootstrap, model_batch_size, replace=True)
                    model_loss = dynamics.nll(
                        member,
                        obs[indices],
                        acts[indices],
                        next_obs[indices],
                    )
                    optimizer = optimizers[f"model{member}"]
                    optimizer.zero_grad(set_to_none=True)
                    model_loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
                    optimizer.step()
                    counters["model_updates"] += 1
            dynamics.requires_grad_(False).eval()
            diagnostics.append(
                {
                    "real_step": counters["real_steps"],
                    **dynamics.diagnostics(
                        obs[validation_indices],
                        acts[validation_indices],
                        next_obs[validation_indices],
                    ),
                    "train_real_indices": train_indices,
                    "validation_real_indices": validation_indices,
                }
            )
            counters["model_refits"] += 1
            model_pool.clear(counters["real_steps"])
            counters["model_pool_clears"] += 1
        if counters["real_steps"] >= warmup:
            if branch_length > 0:
                # New short branches always start at actual recorded real states.
                roots = real_pool.sample(model_rollout_starts, rngs["roots"])
                branch_states = roots["obs"]
                origin_indices = roots["indices"]
                with torch.no_grad():
                    for depth in range(branch_length):
                        if len(branch_states) == 0:
                            break
                        branch_actions, _ = actor.sample(
                            branch_states, generator=generators["model"]
                        )
                        members = torch.randint(
                            model_members,
                            (len(branch_states),),
                            generator=generators["model"],
                        )
                        branch_successors, work = dynamics.sample(
                            branch_states,
                            branch_actions,
                            members,
                            generator=generators["model"],
                        )
                        branch_rewards = np.asarray(
                            task.reward_fn(
                                branch_states.numpy(),
                                branch_actions.numpy(),
                                branch_successors.numpy(),
                            )
                        )
                        branch_terminated = np.asarray(
                            task.termination_fn(branch_successors.numpy()),
                            dtype=bool,
                        )
                        branch_truncated = (
                            depth + 1 == branch_length
                        ) & ~branch_terminated
                        for transition in add_model_batch(
                            model_pool,
                            branch_states,
                            branch_actions,
                            branch_rewards,
                            branch_successors,
                            branch_terminated,
                            branch_truncated,
                            origin_indices,
                            members,
                            real_step=counters["real_steps"],
                            depth=depth,
                        ):
                            append_transition(synthetic, transition)
                        counters["synthetic_transitions"] += len(branch_states)
                        for name, count in work.items():
                            counters[name] += count
                        alive = ~branch_terminated
                        branch_states = branch_successors[alive]
                        origin_indices = origin_indices[alive]
            # Equal optimizer budgets. k=0 takes all B samples from real replay.
            real_count = (
                batch_size if branch_length == 0 else int(batch_size * real_fraction)
            )
            real_batch = real_pool.sample(real_count, rngs["real_replay"])
            fields = tuple(real_pool.data)
            if branch_length > 0:
                fake_batch = model_pool.sample(
                    batch_size - real_count,
                    rngs["model_replay"],
                    real_step=counters["real_steps"],
                )
                counters["maximum_sampled_model_age"] = max(
                    counters["maximum_sampled_model_age"],
                    int(fake_batch["model_age"].max()),
                )
                batch = {
                    name: torch.cat((real_batch[name], fake_batch[name]), dim=0)
                    for name in fields
                }
            else:
                batch = {name: real_batch[name] for name in fields}
            counters["real_training_samples"] += real_count
            counters["model_training_samples"] += batch_size - real_count
            # Complete SAC: twin target minimum, successor entropy and terminal mask.
            with torch.no_grad():
                next_action, next_log_probability = actor.sample(
                    batch["next_obs"], generator=generators["learner"]
                )
                target_first, target_second = target_critic(
                    batch["next_obs"], next_action
                )
                target_value = (
                    torch.minimum(target_first, target_second)
                    - temperature() * next_log_probability
                )
                target = (
                    batch["rewards"] + gamma * (1 - batch["terminated"]) * target_value
                )
            first, second = critic(batch["obs"], batch["actions"])
            critic_loss = (
                0.5 * ((first - target).square() + (second - target).square()).mean()
            )
            optimizers["critic"].zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            optimizers["critic"].step()
            with frozen_parameters(critic):
                policy_action, log_probability = actor.sample(
                    batch["obs"], generator=generators["learner"]
                )
                first, second = critic(batch["obs"], policy_action)
                actor_loss = (
                    temperature().detach() * log_probability
                    - torch.minimum(first, second)
                ).mean()
                optimizers["actor"].zero_grad(set_to_none=True)
                actor_loss.backward()
                optimizers["actor"].step()
            alpha_loss = -(
                temperature() * (log_probability.detach() + target_entropy)
            ).mean()
            optimizers["temperature"].zero_grad(set_to_none=True)
            alpha_loss.backward()
            optimizers["temperature"].step()
            soft_update(target_critic, critic, tau)
            for name in (
                "updates",
                "actor_updates",
                "temperature_updates",
                "target_updates",
            ):
                counters[name] += 1
            losses.append(
                {
                    "real_step": counters["real_steps"],
                    "critic": float(critic_loss.detach()),
                    "actor": float(actor_loss.detach()),
                    "temperature_loss": float(alpha_loss.detach()),
                    "alpha": float(temperature().detach()),
                    "real_samples": real_count,
                    "model_samples": batch_size - real_count,
                }
            )
        observation = successor
        if terminated or truncated:
            counters["episodes"] += 1
            if counters["real_steps"] < boundary:
                env = ContinuousControl(horizon)
                observation = env.reset(seed * 100000 + counters["episodes"])
        if on_steps_complete is not None:
            on_steps_complete(1)
    return env, observation
