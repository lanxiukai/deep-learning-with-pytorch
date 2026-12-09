"""Compare GAE on CartPole fragments ending in failure, a time limit, or a sampling cutoff."""

from itertools import cycle, repeat

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import reset_experiment_dir
from dl_utils.deep_rl.gae import gae
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/gae"
GAMMA = 0.9
TRACE_DECAYS = (0.0, 0.95, 1.0)
MAX_EPISODE_STEPS = 12
SEED = 7
VALUE_ESTIMATE = 2.0


def main():
    from dl_utils.plot._backend import pyplot as plt

    env = CartPole(max_episode_steps=MAX_EPISODE_STEPS)
    fragments = (repeat(1), cycle((0, 1)), (0,))
    transitions, fragment_ends = [], []
    # Push right, alternate directions, then observe one step after resetting.
    for fragment, actions in enumerate(fragments):
        env.reset(SEED + fragment)
        for action in actions:
            _, reward, terminated, truncated, _ = env.step(action)
            transitions.append((reward, terminated, truncated))
            if terminated or truncated:
                break
        fragment_ends.append(len(transitions))

    rewards, terminated, truncated = zip(*transitions, strict=True)
    values = torch.full((len(rewards),), VALUE_ESTIMATE)
    inputs = (
        torch.tensor(rewards),
        values,
        values,
        torch.tensor(terminated),
        torch.tensor(truncated),
    )
    advantages = {
        decay: gae(*inputs, gamma=GAMMA, trace_decay=decay)[0].tolist()
        for decay in TRACE_DECAYS
    }

    reset_experiment_dir(OUTPUT_DIR)
    fig, axes = plt.subplots(
        1, len(fragments), figsize=(10, 3.6), sharey=True, layout="constrained"
    )
    endings = {
        (True, False): "Physical failure",
        (False, True): "Time limit",
        (True, True): "Failure at time limit",
        (False, False): "Sampling cutoff",
    }
    start = 0
    for axis, end in zip(axes, fragment_ends, strict=True):
        steps = range(1, end - start + 1)
        for decay, estimates in advantages.items():
            axis.plot(steps, estimates[start:end], ".-", label=f"λ={decay:g}")
        axis.set_title(endings[terminated[end - 1], truncated[end - 1]])
        if len(steps) == 1:
            axis.set_xticks(steps)
        axis.grid(alpha=0.25)
        start = end
    axes[0].set_ylabel("Estimated advantage")
    axes[0].legend()
    fig.supxlabel("Step in fragment")
    fig.suptitle(f"CartPole-v1 · GAE with V(s) = {VALUE_ESTIMATE:g}, γ = {GAMMA:g}")
    fig.savefig(OUTPUT_DIR / "advantages.png", dpi=160)
    plt.close(fig)
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
