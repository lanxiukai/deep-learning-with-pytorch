"""Joint episode collection and value decomposition updates."""

import numpy as np
import torch

from dl_utils.deep_rl.cooperative import decentralized_actions, target_utilities
from dl_utils.deep_rl.cooperative_env import CooperativeReach
from dl_utils.deep_rl.targets import hard_update


def train_cooperative_phase(
    method,
    seed,
    boundary,
    agents,
    mixer,
    target_agents,
    target_mixer,
    optimizer,
    replay,
    rngs,
    counters,
    episodes,
    losses,
    rewards,
    *,
    batch_episodes,
    epsilon_decay_steps,
    epsilon_final,
    epsilon_start,
    gamma,
    horizon,
    target_every_updates,
    warmup_steps,
    on_steps_complete=None,
):
    """Collect joint episodes and train local values up to one declared boundary."""
    while counters["joint_steps"] < boundary:
        task = CooperativeReach(horizon)
        observations, state, legal = task.reset(seed * 100000 + counters["episodes"])
        episode = {
            name: []
            for name in (
                "observations",
                "states",
                "legal",
                "actions",
                "rewards",
                "next_observations",
                "next_states",
                "next_legal",
                "terminated",
                "truncated",
                "episode_ids",
                "step_ids",
            )
        }
        start_step = counters["joint_steps"]
        while True:
            epsilon = max(
                epsilon_final,
                epsilon_start
                - (epsilon_start - epsilon_final)
                * counters["joint_steps"]
                / epsilon_decay_steps,
            )
            actions = decentralized_actions(
                agents,
                observations,
                legal,
                epsilon=epsilon,
                rng=rngs["actions"],
            )
            (
                successor,
                next_state,
                next_legal,
                reward,
                terminated,
                environment_truncated,
                info,
            ) = task.step(actions)
            cutoff = counters["joint_steps"] + 1 == boundary and not (
                terminated or environment_truncated
            )
            truncated = environment_truncated or cutoff
            for name, value in zip(
                episode,
                (
                    observations,
                    state,
                    legal,
                    actions,
                    reward,
                    successor,
                    next_state,
                    next_legal,
                    terminated,
                    truncated,
                    counters["episodes"],
                    task.steps - 1,
                ),
                strict=True,
            ):
                episode[name].append(
                    value.copy() if isinstance(value, np.ndarray) else value
                )
            rewards.append(reward)
            counters["joint_steps"] += 1
            counters["individual_actions"] += task.num_agents
            counters["collector_cutoffs"] += int(cutoff)
            observations, state, legal = successor, next_state, next_legal
            if terminated or truncated:
                break
        replay.add(episode)
        episodes.append(
            {
                "episode": counters["episodes"],
                "success": info["success"],
                "transitions": episode,
            }
        )
        counters["episodes"] += 1
        # Exactly one update for each eligible real joint step, regardless of episode length.
        eligible_updates = max(
            0, counters["joint_steps"] - max(start_step, warmup_steps - 1)
        )
        for _ in range(eligible_updates):
            batch = replay.sample(batch_episodes, rngs["replay"])
            filled = batch["filled"]
            live = filled & ~batch["terminated"]
            with torch.no_grad():
                local_next = target_utilities(
                    target_agents,
                    batch["next_observations"],
                    batch["next_legal"],
                    live,
                )
                if method == "independent_dqn":
                    # Each independent learner fits its own shared-reward DQN target.
                    target = batch["rewards"][..., None] + gamma * local_next
                else:
                    target = batch["rewards"].clone()
                    if live.any():
                        # One team reward; only live rows need a successor mixer value.
                        target[live] += gamma * target_mixer(
                            local_next[live], batch["next_states"][live]
                        )
            action_values = agents(batch["observations"])
            selected = action_values.gather(-1, batch["actions"][..., None]).squeeze(-1)
            if method == "independent_dqn":
                squared_error = (selected - target).square().mean(dim=-1)
            else:
                team_value = mixer(selected, batch["states"])
                squared_error = (team_value - target).square()
            # A single masked team TD objective, or agent-mean independent objectives.
            loss = 0.5 * (squared_error * filled).sum() / filled.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*agents.parameters(), *mixer.parameters()], 10.0
            )
            optimizer.step()
            counters["updates"] += 1
            counters["sampled_valid_joint_transitions"] += int(filled.sum())
            counters["sampled_padding_positions"] += int((~filled).sum())
            if counters["updates"] % target_every_updates == 0:
                hard_update(target_agents, agents)
                hard_update(target_mixer, mixer)
                counters["target_syncs"] += 1
            losses.append(
                {
                    "update": counters["updates"],
                    "joint_steps": counters["joint_steps"],
                    "loss": float(loss.detach()),
                    "valid_positions": int(filled.sum()),
                    "padding_positions": int((~filled).sum()),
                }
            )
        if on_steps_complete is not None:
            on_steps_complete(counters["joint_steps"] - start_step)


@torch.no_grad()
def evaluate_cooperative(
    agents,
    *,
    seed,
    evaluation_episodes,
    horizon,
):
    agents.eval()
    rng = np.random.default_rng(seed + 10000)
    rows = []
    for episode in range(evaluation_episodes):
        task = CooperativeReach(horizon)
        observations, state, legal = task.reset(seed + episode)
        total, trajectory = 0.0, []
        while True:
            # No state/mixer/target is accepted by this execution API.
            actions = decentralized_actions(
                agents, observations, legal, epsilon=0.0, rng=rng
            )
            successor, next_state, next_legal, reward, terminated, truncated, info = (
                task.step(actions)
            )
            trajectory.append(
                {
                    "local_observations": observations,
                    "state_for_record_only": state,
                    "legal": legal,
                    "joint_actions": actions,
                    "team_reward": reward,
                    "next_local_observations": successor,
                    "next_state_for_record_only": next_state,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            total += reward
            observations, state, legal = successor, next_state, next_legal
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": episode,
                "reset_seed": seed + episode,
                "return": total,
                "success": info["success"],
                "joint_steps": len(trajectory),
                "individual_actions": task.num_agents * len(trajectory),
                "trajectory": trajectory,
            }
        )
    return {
        "episodes": rows,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "success_rate": float(np.mean([row["success"] for row in rows])),
    }
