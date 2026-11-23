"""First-visit MC control with epsilon-greedy actions from the random walk's start."""

from dl_utils.classical_rl.mc_experiment import run_mc_experiment
from dl_utils.classical_rl.monte_carlo import mc_epsilon_greedy
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/mc_control"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 7
GAMMA = 0.95
EPSILON = 0.2
SEED = 42
ALGORITHM_ID = 3010
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 300


def main():
    return run_mc_experiment(
        random_walk(NUM_NONTERMINAL),
        mc_epsilon_greedy,
        entry=__file__,
        output_dir=OUTPUT_DIR,
        config={
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "first_visit_state_action": True,
        },
        training_label="epsilon_soft_mc",
        num_runs=NUM_RUNS,
        num_episodes=NUM_EPISODES,
        gamma=GAMMA,
        seed=SEED,
        algorithm_id=ALGORITHM_ID,
        evaluation_episodes=EVALUATION_EPISODES,
        evaluation_max_steps=EVALUATION_MAX_STEPS,
        epsilon=EPSILON,
    )


if __name__ == "__main__":
    main()
