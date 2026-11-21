"""Independent environment evaluation of an explicitly supplied action rule."""

import numpy as np
import torch


def greedy_discrete(model):
    model.eval()

    @torch.no_grad()
    def action(observation):
        return int(model(torch.as_tensor(observation)[None]).argmax(dim=-1).item())

    return action


@torch.no_grad()
def evaluate_policy(env_factory, action_fn, seeds, *, gamma=1.0):
    records = {
        name: []
        for name in (
            "returns",
            "discounted_returns",
            "lengths",
            "terminated",
            "truncated",
        )
    }
    for seed in seeds:
        env = env_factory()
        observation = env.reset(int(seed))
        total, discounted, length = 0.0, 0.0, 0
        while True:
            action = action_fn(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += reward
            discounted += gamma**length * reward
            length += 1
            if terminated or truncated:
                break
        for name, value in zip(
            records, (total, discounted, length, terminated, truncated)
        ):
            records[name].append(value)
    return {name: np.asarray(values) for name, values in records.items()}
