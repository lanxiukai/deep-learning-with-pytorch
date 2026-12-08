"""Compare clipped and ordinary policy-ratio updates on fresh CartPole-v1 rollouts.

The matched initialization and seeds give both methods the same first rollout
and minibatch order. Measure policy drift on that rollout after each epoch.
"""

import csv
from functools import partial
from itertools import count

import numpy as np
import torch
from tqdm import trange

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
    save_policy_losses,
)
from dl_utils.deep_rl.policy_experiment import make_policy_networks
from dl_utils.deep_rl.ppo import update_ppo_rollout
from dl_utils.deep_rl.sampling import collect_policy_rollout
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/ppo"
SEED = 7
NUM_ROLLOUTS = 40
ROLLOUT_STEPS = 256
EPOCHS = 4
MINIBATCH_SIZE = 64
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 64
GAMMA = 0.98
TRACE_DECAY = 0.95
CLIP_RATIO = 0.2
ACTOR_LR = 3e-4
VALUE_LR = 1e-3
ENTROPY_COEFFICIENT = 0.005
EVALUATION_INTERVAL = 5  # Completed rollout updates.
EVALUATION_SEEDS = range(900_000, 900_100)
VARIANTS = {"ppo_clip": "PPO-Clip", "unclipped_ratio": "Unclipped ratio"}


def save_update_diagnostics(histories):
    from dl_utils.plot._backend import pyplot as plt

    fig, (ratio_ax, kl_ax) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    with (OUTPUT_DIR / "update_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("method", "epoch", "ratio_outside_fraction", "mean_kl_old_new")
        )
        for label, history in histories.items():
            epochs = range(len(history))
            fractions, divergences = zip(*history, strict=True)
            style = "o-" if label == VARIANTS["ppo_clip"] else "x--"
            ratio_ax.plot(epochs, fractions, style, label=label)
            kl_ax.plot(epochs, divergences, style, label=label)
            writer.writerows(
                (label, i, fraction, kl) for i, (fraction, kl) in enumerate(history)
            )
    ratio_ax.set_ylabel(f"Fraction outside [{1 - CLIP_RATIO:g}, {1 + CLIP_RATIO:g}]")
    kl_ax.set_ylabel("Mean KL(old || new) [nats]")
    for ax in (ratio_ax, kl_ax):
        ax.set(
            xlabel="Completed update epochs", xticks=range(EPOCHS + 1), ylim=(0, None)
        )
        ax.grid(axis="y", alpha=0.3)
    kl_ax.legend()
    fig.suptitle("Policy updates on the first CartPole rollout")
    fig.savefig(OUTPUT_DIR / "update_diagnostics.png", dpi=160)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    factory = partial(CartPole, max_episode_steps=MAX_EPISODE_STEPS)
    reset_experiment_dir(OUTPUT_DIR)
    milestones = [*range(0, NUM_ROLLOUTS, EVALUATION_INTERVAL), NUM_ROLLOUTS]
    scores, failures = {}, {}
    diagnostics = {}
    for variant, label in VARIANTS.items():
        # Both methods start from the same networks and collect their own rollouts.
        torch.manual_seed(SEED)
        shuffle_rng = np.random.default_rng(SEED + 3000)
        reset_seeds = count(SEED * 100000)
        actor, value, optimizers = make_policy_networks(HIDDEN_DIM, ACTOR_LR, VALUE_LR)
        env = factory()
        obs = env.reset(next(reset_seeds))
        returns = evaluate_greedy_returns(factory, actor, EVALUATION_SEEDS)
        scores[label] = [float(returns.mean())]
        failures[label] = []
        actor_losses, value_losses = [], []
        diagnostics[label] = [(0.0, 0.0)]
        for rollout in trange(1, NUM_ROLLOUTS + 1, desc=label, unit="rollout"):
            obs, batch = collect_policy_rollout(
                env, obs, actor, value, reset_seeds, ROLLOUT_STEPS
            )
            actor_batch, value_batch = update_ppo_rollout(
                batch,
                actor,
                value,
                optimizers,
                shuffle_rng,
                variant=variant,
                clip_ratio=CLIP_RATIO,
                entropy_coefficient=ENTROPY_COEFFICIENT,
                epochs=EPOCHS,
                gamma=GAMMA,
                minibatch_size=MINIBATCH_SIZE,
                trace_decay=TRACE_DECAY,
                epoch_diagnostics=diagnostics[label] if rollout == 1 else None,
            )
            actor_losses.extend(actor_batch)
            value_losses.extend(value_batch)
            failures[label].append(1000 * batch["terminated"].mean().item())
            if rollout in milestones:
                returns = evaluate_greedy_returns(factory, actor, EVALUATION_SEEDS)
                scores[label].append(float(returns.mean()))
        folder = OUTPUT_DIR / variant
        folder.mkdir()
        save_policy_losses(folder, actor_losses, value_losses, title=label)
        save_cartpole_trajectory(folder, factory(), actor, EVALUATION_SEEDS, returns)
    title = "CartPole-v1 · Clipped and unclipped policy updates"
    save_update_diagnostics(diagnostics)
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        [n * ROLLOUT_STEPS for n in milestones],
        scores,
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_experiment_curve(
        OUTPUT_DIR,
        "training",
        range(ROLLOUT_STEPS, (NUM_ROLLOUTS + 1) * ROLLOUT_STEPS, ROLLOUT_STEPS),
        failures,
        xlabel="Training environment steps",
        ylabel="Failures per 1,000 sampled steps",
        title=title,
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
