"""Compare GAE on CartPole fragments ending in failure, a time limit, or a sampling cutoff."""

import csv
from itertools import cycle, repeat

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import reset_experiment_dir
from dl_utils.deep_rl.policy_gradient import gae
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
    transitions, lengths = [], []
    # Push right, alternate directions, then observe one step after resetting.
    for fragment, actions in enumerate((repeat(1), cycle((0, 1)), (0,))):
        env.reset(SEED + fragment)
        start = len(transitions)
        for step, action in enumerate(actions, 1):
            _, reward, terminated, truncated, _ = env.step(action)
            transitions.append(
                (fragment + 1, step, action, reward, terminated, truncated)
            )
            if terminated or truncated:
                break
        lengths.append(len(transitions) - start)

    _, _, _, rewards, terminated, truncated = zip(*transitions, strict=True)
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
    with (OUTPUT_DIR / "advantages.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Fragment",
                "Step",
                "Action",
                "Reward",
                "Terminated",
                "Truncated",
                *(f"GAE lambda={decay:g}" for decay in advantages),
            ]
        )
        for transition, estimates in zip(
            transitions, zip(*advantages.values(), strict=True), strict=True
        ):
            writer.writerow((*transition, *estimates))

    fig, axes = plt.subplots(
        1, len(lengths), figsize=(10, 3.6), sharey=True, layout="constrained"
    )
    start = 0
    for fragment, (axis, length) in enumerate(zip(axes, lengths, strict=True), 1):
        end = start + length
        for decay, estimates in advantages.items():
            axis.plot(
                range(1, length + 1),
                estimates[start:end],
                marker=".",
                label=f"λ={decay:g}",
            )
        endings = [
            name
            for name, flag in (
                ("failure", terminated[end - 1]),
                ("time limit", truncated[end - 1]),
            )
            if flag
        ]
        axis.set_title(
            f"Fragment {fragment} · {' + '.join(endings) or 'sampling cutoff'}"
        )
        axis.set_xlabel("Step in fragment")
        axis.grid(alpha=0.25)
        start = end
    axes[0].set_ylabel("Estimated advantage")
    axes[0].legend()
    fig.suptitle(f"CartPole-v1 · GAE with V(s) = {VALUE_ESTIMATE:g}, γ = {GAMMA:g}")
    fig.savefig(OUTPUT_DIR / "advantages.png", dpi=160)
    plt.close(fig)
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
