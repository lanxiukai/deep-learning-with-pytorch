"""Compare Sarsa and Expected Sarsa on the same cliff-walking task.

Sarsa bootstraps from the sampled next action and executes it on the next step.
Expected Sarsa averages over the epsilon-greedy action probabilities.
"""

import numpy as np

from dl_utils.classical_rl.cliff_control import run_cliff_control
from dl_utils.classical_rl.sarsa import expected_sarsa_target, sarsa_target
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/sarsa_expected_sarsa"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 12
ALPHA = 0.5
GAMMA = 1.0
EPSILON = 0.1
SEED = 42
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200
METHOD_IDS = {"sarsa": 4100, "expected_sarsa": 4101}


def main():
    reward, next_action = -1.0, 0
    next_values = np.array([1.0, 3.0])
    fixed_targets = {
        "reward": reward,
        "next_values": next_values,
        "sampled_next_action": next_action,
        "sarsa": sarsa_target(reward, GAMMA, next_values, next_action),
        "expected_sarsa": expected_sarsa_target(reward, GAMMA, next_values, EPSILON),
    }
    return run_cliff_control(
        OUTPUT_DIR,
        title="Sarsa and Expected Sarsa",
        method_ids=METHOD_IDS,
        fixed_targets=fixed_targets,
        rows=ROWS,
        cols=COLS,
        num_runs=NUM_RUNS,
        num_episodes=NUM_EPISODES,
        max_episode_steps=MAX_EPISODE_STEPS,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON,
        seed=SEED,
        evaluation_episodes=EVALUATION_EPISODES,
        evaluation_max_steps=EVALUATION_MAX_STEPS,
    )


if __name__ == "__main__":
    main()
