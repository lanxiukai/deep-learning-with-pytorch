"""Train a categorical TRPO policy on LunarLander-v3 or pass --cartpole.

Each rollout supplies fixed generalized advantages for one actor update and
fixed lambda-return targets for value regression. The update log records the
mean KL from the sampling policy and whether the line search accepted the step.
Actor loss is the negative surrogate of the policy retained after line search.
Value loss is measured for each regression minibatch.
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
from dl_utils.deep_rl.gae import rollout_advantages
from dl_utils.deep_rl.policy_experiment import (
    LUNAR_LANDER,
    RolloutEpisodeReturns,
    parse_rollout_task,
    save_policy_results,
    save_training_returns,
)
from dl_utils.deep_rl.sampling import collect_policy_rollout
from dl_utils.deep_rl.trpo import trpo_surrogate, update_trpo_policy
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/trpo"
MAX_KL = 0.01
DAMPING = 0.1
CG_STEPS = 10
BACKTRACK_STEPS = 10


def main(task=LUNAR_LANDER):
    torch.set_num_threads(1)
    with closing(task.env()) as env:
        return train_trpo(task, env)


def train_trpo(task, env):
    torch.manual_seed(task.seed)
    shuffle_rng = np.random.default_rng(task.seed + 3000)
    reset_seeds = count(task.seed * 100_000)
    observation = env.reset(next(reset_seeds))
    actor, value, optimizers = task.make_networks()
    value_optimizer = optimizers["value"]

    milestones = task.milestones
    returns = evaluate_greedy_returns(task.env, actor, task.evaluation_seeds)
    scores = [float(returns.mean())]
    training_returns = RolloutEpisodeReturns()
    actor_losses, value_losses = [], []
    policy_updates = []
    for rollout in trange(1, task.num_rollouts + 1, desc="TRPO", unit="rollout"):
        observation, batch = collect_policy_rollout(
            env, observation, actor, value, reset_seeds, task.rollout_steps
        )
        training_returns.add(batch)
        states = batch["obs"]
        actions, old_log_prob = batch["actions"], batch["old_log_prob"]
        advantages, targets = rollout_advantages(
            batch, gamma=task.gamma, trace_decay=task.trace_decay
        )
        kl = update_trpo_policy(
            actor,
            states,
            actions,
            old_log_prob,
            advantages,
            max_kl=MAX_KL,
            damping=DAMPING,
            cg_steps=CG_STEPS,
            backtrack_steps=BACKTRACK_STEPS,
        )
        policy_updates.append((rollout * task.rollout_steps, kl or 0.0, kl is not None))
        with torch.no_grad():
            log_probs = actor(states).log_softmax(dim=-1)
            actor_losses.append(
                -trpo_surrogate(log_probs, actions, old_log_prob, advantages).item()
            )
        for _ in range(task.epochs):
            order = shuffle_rng.permutation(len(states))
            for start in range(0, len(states), task.minibatch_size):
                indices = order[start : start + task.minibatch_size]
                error = value(states[indices]).squeeze(-1) - targets[indices]
                value_loss = 0.5 * error.square().mean()
                value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
                value_optimizer.step()
                value_losses.append(value_loss.item())
        if rollout in milestones:
            returns = evaluate_greedy_returns(task.env, actor, task.evaluation_seeds)
            scores.append(float(returns.mean()))

    title = f"{env.env_id} · Trust region policy optimization"
    output = OUTPUT_DIR / env.env_id
    reset_experiment_dir(output)
    save_experiment_curve(
        output,
        "evaluation",
        [n * task.rollout_steps for n in milestones],
        {"TRPO": scores},
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_training_returns(output, {"TRPO": training_returns.completed}, title=title)
    with (output / "kl.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Training environment steps",
                "Mean KL (old to new)",
                "KL limit",
                "Accepted",
            ]
        )
        writer.writerows(
            (steps, kl, MAX_KL, accepted) for steps, kl, accepted in policy_updates
        )
    save_policy_results(
        output,
        env,
        actor,
        task.evaluation_seeds,
        returns,
        actor_losses,
        value_losses,
        label="TRPO",
    )
    print(output)
    return output


if __name__ == "__main__":
    main(parse_rollout_task())
