"""Train a categorical CartPole-v1 policy with trust region policy optimization.

Each rollout supplies fixed generalized advantages for one actor update and
fixed lambda-return targets for value regression. The update log records the
mean KL from the sampling policy and whether the line search accepted the step.
Actor loss is the negative surrogate of the policy retained after line search.
Value loss is measured for each regression minibatch.
"""

import csv
from itertools import count

import numpy as np
import torch
from tqdm import trange

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
    save_experiment_curve,
)
from dl_utils.deep_rl.gae import rollout_advantages
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.deep_rl.policy_experiment import (
    RolloutEpisodeReturns,
    save_policy_results,
    save_training_returns,
)
from dl_utils.deep_rl.sampling import collect_policy_rollout
from dl_utils.deep_rl.trpo import trpo_surrogate, update_trpo_policy
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/trpo"
SEED = 7
NUM_ROLLOUTS = 40
ROLLOUT_STEPS = 256
HIDDEN_DIM = 64
GAMMA = 0.98
TRACE_DECAY = 0.95
MAX_KL = 0.01
DAMPING = 0.1
CG_STEPS = 10
BACKTRACK_STEPS = 10
VALUE_EPOCHS = 4
VALUE_MINIBATCH_SIZE = 64
VALUE_LR = 1e-3
EVALUATION_INTERVAL = 5  # Completed rollout updates.
EVALUATION_SEEDS = range(900_000, 900_100)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    shuffle_rng = np.random.default_rng(SEED + 3000)
    reset_seeds = count(SEED * 100_000)
    env = CartPole()
    observation = env.reset(next(reset_seeds))
    actor = CategoricalActor(env.observation_dim, env.num_actions, HIDDEN_DIM)
    value = ValueNetwork(env.observation_dim, HIDDEN_DIM)
    value_optimizer = torch.optim.Adam(value.parameters(), lr=VALUE_LR)

    milestones = [*range(0, NUM_ROLLOUTS, EVALUATION_INTERVAL), NUM_ROLLOUTS]
    returns = evaluate_greedy_returns(CartPole, actor, EVALUATION_SEEDS)
    scores = [float(returns.mean())]
    training_returns = RolloutEpisodeReturns()
    actor_losses, value_losses = [], []
    policy_updates = []
    for rollout in trange(1, NUM_ROLLOUTS + 1, desc="TRPO", unit="rollout"):
        observation, batch = collect_policy_rollout(
            env, observation, actor, value, reset_seeds, ROLLOUT_STEPS
        )
        training_returns.add(batch)
        states = batch["obs"]
        actions, old_log_prob = batch["actions"], batch["old_log_prob"]
        advantages, targets = rollout_advantages(
            batch, gamma=GAMMA, trace_decay=TRACE_DECAY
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
        policy_updates.append((rollout * ROLLOUT_STEPS, kl or 0.0, kl is not None))
        with torch.no_grad():
            log_probs = actor(states).log_softmax(dim=-1)
            actor_losses.append(
                -trpo_surrogate(log_probs, actions, old_log_prob, advantages).item()
            )
        for _ in range(VALUE_EPOCHS):
            order = shuffle_rng.permutation(len(states))
            for start in range(0, len(states), VALUE_MINIBATCH_SIZE):
                indices = order[start : start + VALUE_MINIBATCH_SIZE]
                error = value(states[indices]).squeeze(-1) - targets[indices]
                value_loss = 0.5 * error.square().mean()
                value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
                value_optimizer.step()
                value_losses.append(value_loss.item())
        if rollout in milestones:
            returns = evaluate_greedy_returns(CartPole, actor, EVALUATION_SEEDS)
            scores.append(float(returns.mean()))

    title = "CartPole-v1 · Trust region policy optimization"
    reset_experiment_dir(OUTPUT_DIR)
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        [n * ROLLOUT_STEPS for n in milestones],
        {"TRPO": scores},
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_training_returns(OUTPUT_DIR, {"TRPO": training_returns.completed}, title=title)
    with (OUTPUT_DIR / "kl.csv").open("w", newline="") as stream:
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
        OUTPUT_DIR,
        CartPole(),
        actor,
        EVALUATION_SEEDS,
        returns,
        actor_losses,
        value_losses,
        label="TRPO",
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
