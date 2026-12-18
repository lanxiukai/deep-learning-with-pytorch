"""Train a categorical TRPO policy on LunarLander-v3 or pass --cartpole."""

from contextlib import closing
from itertools import count

import numpy as np
import torch
from tqdm import trange

from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
)
from dl_utils.deep_rl.gae import rollout_advantages
from dl_utils.deep_rl.policy_experiment import (
    LUNAR_LANDER,
    RolloutEpisodeReturns,
    parse_rollout_task,
    save_greedy_episode,
    save_rollout_curves,
)
from dl_utils.deep_rl.sampling import collect_policy_rollout
from dl_utils.deep_rl.trpo import update_trpo_policy
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/trpo"
MAX_KL = 0.01
DAMPING = 0.1
CG_STEPS = 10
BACKTRACK_STEPS = 10
BACKTRACK_FACTOR = 0.5  # Fraction of the step retained after rejection, in (0, 1).


def train_trpo(task, env):
    torch.manual_seed(task.seed)
    shuffle_rng = np.random.default_rng(task.seed + 3000)
    reset_seeds = count(task.seed * 100_000)
    observation = env.reset(next(reset_seeds))
    actor, critic, optimizers = task.make_networks()
    value_optimizer = optimizers["critic"]

    milestones = task.milestones
    returns = evaluate_greedy_returns(task.env, actor, task.seeds_for(0))
    scores = [float(returns.mean())]
    training_returns = RolloutEpisodeReturns()
    for rollout in trange(1, task.num_rollouts + 1, desc="TRPO", unit="rollout"):
        observation, batch = collect_policy_rollout(
            env, observation, actor, critic, reset_seeds, task.rollout_steps
        )
        training_returns.add(batch)
        states = batch["obs"]
        advantages, targets = rollout_advantages(
            batch, gamma=task.gamma, trace_decay=task.trace_decay
        )
        update_trpo_policy(
            actor,
            states,
            batch["actions"],
            batch["old_log_prob"],
            advantages,
            max_kl=MAX_KL,
            damping=DAMPING,
            cg_steps=CG_STEPS,
            backtrack_steps=BACKTRACK_STEPS,
            backtrack_factor=BACKTRACK_FACTOR,
        )

        for _ in range(task.epochs):
            order = shuffle_rng.permutation(len(states))
            for start in range(0, len(states), task.minibatch_size):
                indices = order[start : start + task.minibatch_size]
                error = critic(states[indices]).squeeze(-1) - targets[indices]
                value_loss = 0.5 * error.square().mean()
                value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                value_optimizer.step()

        if rollout in milestones:
            returns = evaluate_greedy_returns(task.env, actor, task.seeds_for(rollout))
            scores.append(float(returns.mean()))

    output = OUTPUT_DIR / env.env_id
    reset_experiment_dir(output)
    save_rollout_curves(
        output,
        task,
        {"TRPO": scores},
        {"TRPO": training_returns.completed},
        title=f"{env.env_id} · Trust region policy optimization",
    )
    save_greedy_episode(
        output, env, actor, task.evaluation_seeds, returns, label="TRPO"
    )
    print(output)
    return output


def main(task=LUNAR_LANDER):
    torch.set_num_threads(1)
    with closing(task.env()) as env:
        return train_trpo(task, env)


if __name__ == "__main__":
    main(parse_rollout_task())
