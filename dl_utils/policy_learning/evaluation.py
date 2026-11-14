"""Frozen policies in independent real closed-loop environments, never replay."""

from collections import deque
from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.policy_learning.datasets import FrozenDataset
from dl_utils.policy_learning.demonstrations import DetourReaching
from dl_utils.policy_learning.sampling import (
    ActionDDPM,
    execution_window,
    integrate_flow,
)


@torch.no_grad()
def evaluate_diffusion(
    model, recipe, metadata, *, seed: int, episodes: int, execution_horizon: int
):
    model.eval()
    dataset = FrozenDataset({}, metadata)
    generator = torch.Generator().manual_seed(seed)
    sampler = ActionDDPM(recipe["denoising_steps"])
    started, rows = perf_counter(), []
    for episode in range(episodes):
        env = DetourReaching()
        observation = env.reset(seed=seed + episode)
        history = deque(
            [observation.copy() for _ in range(recipe["observation_horizon"])],
            maxlen=recipe["observation_horizon"],
        )
        total, blocks, calls, actual_steps = 0.0, 0, 0, 0
        trajectory = []
        done, truncated = False, False
        info = {"success": False, "collision": False}
        while not (done or truncated):
            condition = torch.as_tensor(
                dataset.normalize_observations(np.array(history))[None],
                dtype=torch.float32,
            )
            if recipe["method"] == "diffusion_policy":
                actions, count = sampler.sample(
                    model,
                    condition,
                    prediction_horizon=recipe["prediction_horizon"],
                    action_dim=recipe["action_dim"],
                    generator=generator,
                )
            else:
                actions, count = model(condition), 1
            block = execution_window(
                actions,
                observation_horizon=recipe["observation_horizon"],
                execution_horizon=execution_horizon,
            )
            physical = np.clip(
                dataset.denormalize_actions(block[0].numpy()),
                metadata["action_low"],
                metadata["action_high"],
            ).astype(np.float32)
            blocks += 1
            calls += count
            # Only the execution slice is acted on; a new block uses new observations.
            for action in physical:
                successor, reward, done, truncated, info = env.step(action)
                trajectory.append(
                    {
                        "observation": observation.tolist(),
                        "action": action.tolist(),
                        "reward": reward,
                        "successor": successor.tolist(),
                        "terminated": done,
                        "truncated": truncated,
                    }
                )
                observation = successor
                history.append(successor.copy())
                total += reward
                actual_steps += 1
                if done or truncated:
                    break
        rows.append(
            {
                "episode": episode,
                "reset_seed": seed + episode,
                "return": total,
                "success": info["success"],
                "collision": info["collision"],
                "terminated": done,
                "truncated": truncated,
                "environment_steps": actual_steps,
                "action_blocks": blocks,
                "policy_calls": calls,
                "observation_encoder_calls": blocks
                if recipe["method"] == "diffusion_policy"
                else 0,
                "trajectory": trajectory,
            }
        )
    return {
        "episodes": rows,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "seconds": perf_counter() - started,
        "evaluation_seed": seed,
        "execution_horizon": execution_horizon,
    }


@torch.no_grad()
def evaluate_fql(
    models, recipe, metadata, *, seed: int, episodes: int, zero_noise: bool = False
):
    for model in models.values():
        model.eval()
    dataset = FrozenDataset({}, metadata)
    generator = torch.Generator().manual_seed(seed)
    started, rows = perf_counter(), []
    for episode in range(episodes):
        env = ContinuousControl(
            **metadata["environment"],
            action_low=metadata["action_low"],
            action_high=metadata["action_high"],
        )
        observation = env.reset(seed=seed + episode)
        total, calls, steps = 0.0, 0, 0
        trajectory = []
        while True:
            condition = torch.as_tensor(
                dataset.normalize_observations(observation)[None], dtype=torch.float32
            )
            noise = (
                torch.zeros((1, recipe["action_dim"]))
                if zero_noise
                else torch.randn((1, recipe["action_dim"]), generator=generator)
            )
            if recipe["method"] == "gaussian_bc":
                action, count = models["policy"](condition), 1
            elif recipe["method"] == "flow_bc":
                action, count = integrate_flow(
                    models["teacher"], condition, noise, steps=recipe["flow_steps"]
                )
            else:
                action, count = models["student"](condition, noise).clamp(-1, 1), 1
            physical = np.clip(
                dataset.denormalize_actions(action[0].numpy()),
                metadata["action_low"],
                metadata["action_high"],
            ).astype(np.float32)
            successor, reward, done, truncated, _ = env.step(physical)
            trajectory.append(
                {
                    "observation": observation.tolist(),
                    "action": physical.tolist(),
                    "reward": reward,
                    "successor": successor.tolist(),
                    "terminated": done,
                    "truncated": truncated,
                }
            )
            total, calls, steps = total + reward, calls + count, steps + 1
            observation = successor
            if done or truncated:
                break
        rows.append(
            {
                "episode": episode,
                "reset_seed": seed + episode,
                "return": total,
                "environment_steps": steps,
                "policy_calls": calls,
                "terminated": done,
                "truncated": truncated,
                "trajectory": trajectory,
            }
        )
    return {
        "episodes": rows,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "seconds": perf_counter() - started,
        "evaluation_seed": seed,
        "zero_noise": zero_noise,
    }
