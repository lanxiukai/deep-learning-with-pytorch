"""Compare PPO-Penalty, PPO-Clip and an unclipped baseline on LunarLander-v3.

The actors use the same initialization, first rollout and minibatch order,
then collect their own data. Pass --cartpole for the smaller CartPole-v1 run.
"""

import csv
from contextlib import closing
from itertools import count

import numpy as np
import torch
from tqdm import trange

from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
    save_experiment_curve,
)
from dl_utils.deep_rl.policy_experiment import (
    LUNAR_LANDER,
    RolloutEpisodeReturns,
    parse_rollout_task,
    save_policy_results,
    save_training_returns,
)
from dl_utils.deep_rl.ppo import adapt_kl_penalty, kl_target_band, update_ppo_rollout
from dl_utils.deep_rl.sampling import collect_policy_rollout
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/ppo"
INITIAL_BETA = 1.0
ACTOR_LR = 3e-4
ENTROPY_COEFFICIENT = 0.005
VARIANTS = {
    "ppo_penalty": "PPO-Penalty",
    "ppo_clip": "PPO-Clip",
    "unclipped_ratio": "Unclipped ratio",
}


def main(task=LUNAR_LANDER):
    torch.set_num_threads(1)
    output = OUTPUT_DIR / task.env.env_id
    scores = {}
    diagnostics = {}
    training_returns = {}
    for variant, label in VARIANTS.items():
        with closing(task.env()) as env:
            if not scores:
                reset_experiment_dir(output)
            scores[label], training_returns[label], diagnostics[label] = train_ppo(
                task, env, variant, output / variant
            )
    title = f"{task.env.env_id} · PPO and the unclipped baseline"
    save_update_diagnostics(output, task, diagnostics)
    save_experiment_curve(
        output,
        "evaluation",
        [n * task.rollout_steps for n in task.milestones],
        scores,
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_training_returns(output, training_returns, title=title)
    print(output)
    return output


def train_ppo(task, env, variant, output):
    torch.manual_seed(task.seed)
    shuffle_rng = np.random.default_rng(task.seed + 3000)
    reset_seeds = count(task.seed * 100_000)
    obs = env.reset(next(reset_seeds))
    actor, value, optimizers = task.make_networks(actor_lr=ACTOR_LR)

    label = VARIANTS[variant]
    milestones = task.milestones
    returns = evaluate_greedy_returns(task.env, actor, task.evaluation_seeds)
    scores = [float(returns.mean())]
    diagnostics = [(0.0, 0.0)]
    episode_returns = RolloutEpisodeReturns()
    actor_losses, value_losses = [], []
    beta = INITIAL_BETA
    penalty_history = []
    for rollout in trange(1, task.num_rollouts + 1, desc=label, unit="rollout"):
        obs, batch = collect_policy_rollout(
            env, obs, actor, value, reset_seeds, task.rollout_steps
        )
        episode_returns.add(batch)
        actor_batch, value_batch, mean_kl = update_ppo_rollout(
            batch,
            actor,
            value,
            optimizers,
            shuffle_rng,
            variant=variant,
            beta=beta,
            clip_ratio=task.ppo_clip_ratio,
            entropy_coefficient=ENTROPY_COEFFICIENT,
            epochs=task.epochs,
            gamma=task.gamma,
            minibatch_size=task.minibatch_size,
            trace_decay=task.trace_decay,
            epoch_diagnostics=diagnostics if rollout == 1 else None,
        )
        if variant == "ppo_penalty":
            penalty_history.append((beta, mean_kl))
            beta = adapt_kl_penalty(beta, mean_kl, task.ppo_target_kl)
        actor_losses.extend(actor_batch)
        value_losses.extend(value_batch)
        if rollout in milestones:
            returns = evaluate_greedy_returns(task.env, actor, task.evaluation_seeds)
            scores.append(float(returns.mean()))
    save_policy_results(
        output,
        env,
        actor,
        task.evaluation_seeds,
        returns,
        actor_losses,
        value_losses,
        label=label,
    )
    if penalty_history:
        save_penalty_diagnostics(output, penalty_history, task.ppo_target_kl)
    return scores, episode_returns.completed, diagnostics


def save_penalty_diagnostics(output, history, target_kl):
    """Pair the beta used during each rollout update with its resulting KL."""
    from dl_utils.plot._backend import pyplot as plt

    with (output / "penalty.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rollout", "beta", "mean_kl_old_new", "target_kl"))
        writer.writerows(
            (i, beta, kl, target_kl) for i, (beta, kl) in enumerate(history, 1)
        )
    rollouts = range(1, len(history) + 1)
    betas, divergences = zip(*history, strict=True)
    fig, (kl_ax, beta_ax) = plt.subplots(
        2, 1, figsize=(8, 5), sharex=True, layout="constrained"
    )
    kl_ax.plot(rollouts, divergences, ".-")
    for limit in kl_target_band(target_kl):
        kl_ax.axhline(limit, color="tab:orange", linestyle="--")
    kl_ax.set(ylabel="Mean KL(old || new) [nats]", ylim=(0, None))
    beta_ax.plot(rollouts, betas, ".-")
    beta_ax.set(xlabel="Rollout", ylabel="Penalty coefficient β", yscale="log")
    fig.suptitle("PPO-Penalty · KL above the band doubles the next β, below halves it")
    fig.savefig(output / "penalty.png", dpi=160)
    plt.close(fig)


def save_update_diagnostics(output, task, histories):
    from dl_utils.plot._backend import pyplot as plt

    fig, (ratio_ax, kl_ax) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    with (output / "update_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("method", "epoch", "ratio_outside_fraction", "mean_kl_old_new")
        )
        for index, (label, history) in enumerate(histories.items()):
            style = ("o-", "s--", "x:")[index]
            epochs = range(len(history))
            fractions, divergences = zip(*history, strict=True)
            ratio_ax.plot(epochs, fractions, style, label=label)
            kl_ax.plot(epochs, divergences, style, label=label)
            writer.writerows(
                (label, i, fraction, kl) for i, (fraction, kl) in enumerate(history)
            )
    epsilon = task.ppo_clip_ratio
    ratio_ax.set_ylabel(f"Fraction outside [{1 - epsilon:g}, {1 + epsilon:g}]")
    kl_ax.set_ylabel("Mean KL(old || new) [nats]")
    for ax in (ratio_ax, kl_ax):
        ax.set(
            xlabel="Completed update epochs",
            xticks=range(task.epochs + 1),
            ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.3)
    kl_ax.legend()
    fig.suptitle(f"Policy updates on the first {task.env.env_id} rollout")
    fig.savefig(output / "update_diagnostics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main(parse_rollout_task())
