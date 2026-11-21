"""Behavior cloning, IQL and CQL updates on frozen offline data."""

import torch

from dl_utils.deep_rl.targets import frozen_parameters, sac_bootstrap, soft_update
from dl_utils.policy_learning.offline_losses import (
    advantage_weights,
    cql_penalty,
    expectile_loss,
)


def train_offline_update(
    method,
    dataset,
    actor,
    models,
    optimizers,
    rng,
    counters,
    diagnostics,
    history,
    seen,
    low,
    high,
    target_entropy,
    uniform_log_density,
    *,
    advantage_inverse_temperature,
    batch_size,
    candidates_per_source,
    cql_coefficient,
    cql_temperature,
    expectile,
    gamma,
    maximum_weight,
    tau,
    record_audit=None,
):
    """Apply one fixed-data update and optionally expose the first-step audit."""
    raw = dataset.sample(batch_size, rng, split="train")
    obs = torch.tensor(raw["observations"], dtype=torch.float32)
    actions = torch.tensor(raw["actions"], dtype=torch.float32)
    next_obs = torch.tensor(raw["next_observations"], dtype=torch.float32)
    rewards = torch.tensor(raw["rewards"], dtype=torch.float32)[:, None]
    mask = 1 - torch.tensor(raw["terminated"], dtype=torch.float32)[:, None]
    normalized, next_normalized = (
        actor.normalize(obs),
        actor.normalize(next_obs),
    )
    value_loss_value, critic_loss_value, gap_value, alpha_value = (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    if method == "bc":
        actor_loss = -actor.log_prob(obs, actions).mean()
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
    elif method == "iql":
        # V -> actor with updated V/old target Q -> Q -> target EMA.
        with torch.no_grad():
            old_q1, old_q2 = models["target_critic"](normalized, actions)
            old_min_q = torch.minimum(old_q1, old_q2)
        value_prediction = models["value"](normalized)
        value_loss = expectile_loss(old_min_q - value_prediction, expectile).mean()
        optimizers["value"].zero_grad()
        value_loss.backward()
        optimizers["value"].step()
        counters["value_updates"] += 1
        with torch.no_grad():
            updated_value = models["value"](normalized)
            weights = advantage_weights(
                old_min_q - updated_value,
                advantage_inverse_temperature,
                maximum_weight,
            )
        actor_loss = -(weights * actor.log_prob(obs, actions)).mean()
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
        with torch.no_grad():
            next_value = models["value"](next_normalized)
            target = rewards + gamma * mask * next_value
        if counters["updates"] == 0 and record_audit is not None:
            record_audit(
                "iql_update",
                {
                    "old_target_min_q": old_min_q.numpy(),
                    "value_before": value_prediction.detach().numpy(),
                    "updated_value": updated_value.numpy(),
                    "actor_weights": weights.numpy(),
                    "rewards": rewards.numpy(),
                    "bootstrap_mask": mask.numpy(),
                    "next_value": next_value.numpy(),
                    "q_target": target.numpy(),
                },
            )
        q1, q2 = models["critic"](normalized, actions)
        critic_loss = 0.5 * ((q1 - target).square() + (q2 - target).square()).mean()
        optimizers["critic"].zero_grad()
        critic_loss.backward()
        optimizers["critic"].step()
        counters["critic_updates"] += 1
        soft_update(models["target_critic"], models["critic"], tau)
        counters["target_updates"] += 1
        value_loss_value, critic_loss_value = (
            float(value_loss.detach()),
            float(critic_loss.detach()),
        )
    else:
        with torch.no_grad():
            next_action, next_log_prob = actor.sample(next_obs)
            target_q1, target_q2 = models["target_critic"](next_normalized, next_action)
            target = rewards + gamma * mask * sac_bootstrap(
                target_q1, target_q2, next_log_prob, models["temperature"]()
            )
        q1, q2 = models["critic"](normalized, actions)
        bellman_loss = 0.5 * ((q1 - target).square() + (q2 - target).square()).mean()
        if method == "cql":
            with torch.no_grad():
                count = candidates_per_source
                repeated_obs = obs[:, None, :].expand(-1, count, -1).reshape(-1, 4)
                repeated_next = (
                    next_obs[:, None, :].expand(-1, count, -1).reshape(-1, 4)
                )
                current_actions, current_logp = actor.sample(repeated_obs)
                next_actions, next_logp = actor.sample(repeated_next)
                uniform_actions = low + (high - low) * torch.rand(batch_size, count, 2)
                candidates = torch.cat(
                    (
                        uniform_actions,
                        current_actions.reshape(batch_size, count, 2),
                        next_actions.reshape(batch_size, count, 2),
                    ),
                    dim=1,
                )
                densities = torch.cat(
                    (
                        uniform_log_density.expand(batch_size, count, 1),
                        current_logp.reshape(batch_size, count, 1),
                        next_logp.reshape(batch_size, count, 1),
                    ),
                    dim=1,
                )
            # Every proposal, including next-policy actions, is evaluated at s.
            current_states = (
                normalized[:, None, :].expand(-1, 3 * count, -1).reshape(-1, 4)
            )
            candidate_q1, candidate_q2 = models["critic"](
                current_states, candidates.reshape(-1, 2)
            )
            penalty1 = cql_penalty(
                q1,
                candidate_q1.reshape(batch_size, 3 * count, 1),
                densities,
                temperature=cql_temperature,
            )
            penalty2 = cql_penalty(
                q2,
                candidate_q2.reshape(batch_size, 3 * count, 1),
                densities,
                temperature=cql_temperature,
            )
            if counters["updates"] == 0 and record_audit is not None:
                record_audit(
                    "cql_proposal",
                    {
                        "observations": obs.numpy(),
                        "next_observations": next_obs.numpy(),
                        "normalized_observations": normalized.numpy(),
                        "candidate_critic_observations": current_states.reshape(
                            batch_size, 3 * count, 4
                        ).numpy(),
                        "candidate_actions": candidates.numpy(),
                        "proposal_log_prob": densities.numpy(),
                        "data_q1": q1.detach().numpy(),
                        "candidate_q1": candidate_q1.detach()
                        .reshape(batch_size, 3 * count, 1)
                        .numpy(),
                        "penalty1": penalty1.detach().numpy(),
                    },
                )
            gap = (penalty1 + penalty2).mean()
            critic_loss = bellman_loss + cql_coefficient * gap
            gap_value = float(gap.detach())
            counters["candidate_q_evaluations"] += 2 * batch_size * 3 * count
        else:
            critic_loss = bellman_loss  # beta_CQL=0 direct offline-SAC baseline.
        optimizers["critic"].zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(models["critic"].parameters(), 10.0)
        optimizers["critic"].step()
        counters["critic_updates"] += 1
        with frozen_parameters(models["critic"]):
            policy_action, log_prob = actor.sample(obs)
            policy_q1, policy_q2 = models["critic"](normalized, policy_action)
            actor_loss = (
                models["temperature"]().detach() * log_prob
                - torch.minimum(policy_q1, policy_q2)
            ).mean()
            optimizers["actor"].zero_grad()
            actor_loss.backward()
            optimizers["actor"].step()
        temperature_loss = -(
            models["temperature"]() * (log_prob.detach() + target_entropy)
        ).mean()
        optimizers["temperature"].zero_grad()
        temperature_loss.backward()
        optimizers["temperature"].step()
        counters["temperature_updates"] += 1
        soft_update(models["target_critic"], models["critic"], tau)
        counters["target_updates"] += 1
        critic_loss_value, alpha_value = (
            float(critic_loss.detach()),
            float(models["temperature"]().detach()),
        )
    counters["updates"] += 1
    counters["actor_updates"] += 1
    seen.update(map(int, raw["episode_ids"]))
    history.append(float(actor_loss.detach()))
    diagnostics.append([value_loss_value, critic_loss_value, gap_value, alpha_value])
