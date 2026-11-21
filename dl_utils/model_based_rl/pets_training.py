"""Probabilistic model fitting and particle-based control."""

from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.model_based_rl.planning import cem_update, particle_returns


def train_pets_phase(
    task,
    observation,
    dynamics,
    optimizers,
    rngs,
    generator,
    counters,
    data,
    diagnostics,
    losses,
    bootstrap_indices,
    plan_action,
    seed,
    boundary,
    *,
    horizon,
    model_batch_size,
    model_updates,
    planning_horizon,
    refit_every,
    warmup,
    on_steps_complete=None,
):
    """Collect experience and refit PETS dynamics up to the checkpoint boundary."""
    while counters["real_steps"] < boundary:
        if counters["real_steps"] < warmup:
            action = (
                rngs["collection"]
                .uniform(task.action_low, task.action_high)
                .astype(np.float32)
            )
        else:
            action, work = plan_action(
                dynamics, task, observation, method="cem", generator=generator
            )
            for name, count in work.items():
                counters[name] += count
        successor, reward, terminated, environment_truncated, _ = task.step(action)
        cutoff = counters["real_steps"] + 1 == boundary and not (
            terminated or environment_truncated
        )
        truncated = environment_truncated or cutoff
        for name, value in zip(
            data,
            (
                observation.copy(),
                action.copy(),
                reward,
                successor.copy(),
                terminated,
                truncated,
                counters["episodes"],
                environment_truncated,
                cutoff,
            ),
            strict=True,
        ):
            data[name].append(value)
        counters["real_steps"] += 1
        counters["collector_cutoffs"] += int(cutoff)
        if counters["real_steps"] >= warmup and (
            counters["real_steps"] % refit_every == 0
            or counters["real_steps"] == boundary
        ):
            physical = {name: np.asarray(values) for name, values in data.items()}
            train_indices = np.flatnonzero(physical["episode_ids"] % 5 != 0)
            validation_indices = np.flatnonzero(physical["episode_ids"] % 5 == 0)
            observations = torch.as_tensor(physical["obs"], dtype=torch.float32)
            actions = torch.as_tensor(physical["actions"], dtype=torch.float32)
            successors = torch.as_tensor(physical["next_obs"], dtype=torch.float32)
            dynamics.requires_grad_(True).train()
            dynamics.fit_normalization(
                observations[train_indices],
                actions[train_indices],
                successors[train_indices],
            )
            before = dynamics.diagnostics(
                observations[validation_indices],
                actions[validation_indices],
                successors[validation_indices],
            )
            # Each independent model sees its own fixed bootstrap resample for this refit.
            for member, network in enumerate(dynamics.members):
                rng = rngs[f"bootstrap{member}"]
                bootstrap = rng.choice(train_indices, len(train_indices), replace=True)
                bootstrap_indices[f"member{member}"] = bootstrap
                for _ in range(model_updates):
                    indices = rng.choice(bootstrap, model_batch_size, replace=True)
                    model_loss = dynamics.nll(
                        member,
                        observations[indices],
                        actions[indices],
                        successors[indices],
                    )
                    optimizer = optimizers[f"member{member}"]
                    optimizer.zero_grad(set_to_none=True)
                    model_loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
                    optimizer.step()
                    counters["model_updates"] += 1
                    losses.append(
                        {
                            "real_step": counters["real_steps"],
                            "member": member,
                            "nll": float(model_loss.detach()),
                        }
                    )
            dynamics.requires_grad_(False).eval()
            after = dynamics.diagnostics(
                observations[validation_indices],
                actions[validation_indices],
                successors[validation_indices],
            )
            # Open-loop drift on held-out real actions, never on training trajectories.
            first = validation_indices[0]
            predicted = observations[first : first + 1]
            drift = []
            with torch.no_grad():
                for depth in range(min(planning_horizon, len(observations) - first)):
                    index = first + depth
                    if physical["episode_ids"][index] != physical["episode_ids"][first]:
                        break
                    delta, _, _ = dynamics.moments(
                        predicted, actions[index : index + 1]
                    )
                    predicted = predicted + delta
                    drift.append(
                        float(
                            (predicted - successors[index : index + 1]).square().mean()
                        )
                    )
            diagnostics.append(
                {
                    "real_step": counters["real_steps"],
                    "before_refit": before,
                    "after_refit": after,
                    "held_out_open_loop_mse_by_depth": drift,
                    "train_real_indices": train_indices,
                    "validation_real_indices": validation_indices,
                }
            )
            counters["model_refits"] += 1
        observation = successor
        if terminated or truncated:
            counters["episodes"] += 1
            if counters["real_steps"] < boundary:
                task = ContinuousControl(horizon)
                observation = task.reset(seed * 100000 + counters["episodes"])
        if on_steps_complete is not None:
            on_steps_complete(1)
    return task, observation


@torch.no_grad()
def select_pets_action(
    dynamics,
    task,
    observation,
    *,
    method,
    generator,
    planning_horizon,
    cem_iterations,
    candidate_count,
    particles,
    gamma,
    elite_count,
    cem_smoothing,
    min_variance_fraction,
):
    low, high = torch.as_tensor(task.action_low), torch.as_tensor(task.action_high)
    middle, half_range = (high + low) / 2, (high - low) / 2
    mean = middle.expand(planning_horizon, -1).clone()
    variance = half_range.square().expand_as(mean).clone()
    cost = {
        "model_samples": 0,
        "model_forward_calls": 0,
        "candidate_sequences": 0,
        "particle_trajectories": 0,
        "planning_iterations": 0,
    }
    iterations = cem_iterations if method == "cem" else 1
    population = (
        candidate_count if method == "cem" else candidate_count * cem_iterations
    )
    chosen = mean
    for _ in range(iterations):
        candidates = mean + variance.sqrt() * torch.randn(
            (population, planning_horizon, 2), generator=generator
        )
        candidates = candidates.clamp(low, high)
        scores, work = particle_returns(
            dynamics,
            task,
            observation,
            candidates,
            particles=particles,
            gamma=gamma,
            generator=generator,
        )
        for name, count in work.items():
            cost[name] += count
        cost["planning_iterations"] += 1
        chosen = candidates[int(scores.argmax())]
        if method == "cem":
            elites = candidates[scores.topk(elite_count).indices]
            mean, variance = cem_update(
                mean,
                variance,
                elites,
                smoothing=cem_smoothing,
                minimum_variance=min_variance_fraction * half_range.square(),
            )
    # Receding horizon executes only the first action, then reads a real observation.
    return chosen[0].clamp(low, high).numpy(), cost


@torch.no_grad()
def evaluate_pets_controller(
    dynamics,
    *,
    method,
    seed,
    plan_action,
    evaluation_episodes,
    horizon,
):
    generator = torch.Generator().manual_seed(seed + 9000)
    random = np.random.default_rng(seed + 10000)
    rows, started = [], perf_counter()
    for episode in range(evaluation_episodes):
        task = ContinuousControl(horizon)
        observation = task.reset(seed + episode)
        total, steps = 0.0, 0
        costs = {
            "model_samples": 0,
            "model_forward_calls": 0,
            "candidate_sequences": 0,
            "particle_trajectories": 0,
            "planning_iterations": 0,
        }
        trajectory = []
        while True:
            if method in ("cem", "random_shooting"):
                action, work = plan_action(
                    dynamics, task, observation, method=method, generator=generator
                )
                for name, count in work.items():
                    costs[name] += count
            elif method == "expert":
                action = task.expert(observation)
            else:
                action = random.uniform(task.action_low, task.action_high).astype(
                    np.float32
                )
            successor, reward, terminated, truncated, _ = task.step(action)
            trajectory.append(
                {
                    "observation": observation,
                    "action": action,
                    "successor": successor,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            total, steps = total + reward, steps + 1
            observation = successor
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": episode,
                "reset_seed": seed + episode,
                "return": total,
                "real_steps": steps,
                "terminated": terminated,
                "truncated": truncated,
                **costs,
                "trajectory": trajectory,
            }
        )
    return {
        "episodes": rows,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "seconds": perf_counter() - started,
    }
