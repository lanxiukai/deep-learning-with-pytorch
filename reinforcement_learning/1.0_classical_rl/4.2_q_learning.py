"""Train Q-learning on the cliff and compare greedy targets on one fixed transition.

Q-learning selects and evaluates the next action with the same table.
The Double Q target uses a second table to evaluate the selected action.
"""

import numpy as np

from dl_utils.classical_rl.cliff_control import run_cliff_control
from dl_utils.classical_rl.q_learning import greedy_target
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/q_learning"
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
METHOD_IDS = {"q_learning": 4102}


def main():
    reward = -1.0
    selector = np.array([1.0, 3.0])
    evaluator = np.array([4.0, 2.0])
    fixed_targets = {
        "reward": reward,
        "selector": selector,
        "evaluator": evaluator,
        "greedy_next_action": int(selector.argmax()),
        "q_learning": greedy_target(reward, GAMMA, selector, selector),
        "double_q": greedy_target(reward, GAMMA, selector, evaluator),
    }
    return run_cliff_control(
        OUTPUT_DIR,
        title="Q-learning",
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
