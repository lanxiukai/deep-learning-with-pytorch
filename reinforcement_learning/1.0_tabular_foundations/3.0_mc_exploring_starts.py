"""Every-visit MC control with uniformly sampled starting states and actions.

In this 2x2 grid each nonterminal corner borders both terminal corners. Side
slip gives every action a chance to terminate, even when the policy faces a wall.
"""

from dl_utils.classical_rl.mc_experiment import run_mc_experiment
from dl_utils.classical_rl.monte_carlo import mc_exploring_starts
from dl_utils.classical_rl.tabular import gridworld
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/mc_exploring_starts"
NUM_RUNS = 20
NUM_EPISODES = 300
SLIP_PROBABILITY = 0.2
GAMMA = 0.95
SEED = 42
ALGORITHM_ID = 3030
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 300


def main():
    if not 0 < SLIP_PROBABILITY <= 1:
        raise ValueError(
            "This grid needs 0 < SLIP_PROBABILITY <= 1 to ensure termination."
        )
    return run_mc_experiment(
        gridworld(2, 2, slip_probability=SLIP_PROBABILITY),
        mc_exploring_starts,
        entry=__file__,
        output_dir=OUTPUT_DIR,
        config={
            "task": "2x2_gridworld",
            "slip_probability": SLIP_PROBABILITY,
            "start_distribution": "Uniform over nonterminal state-action pairs",
            "first_visit_state_action": False,
        },
        training_label="mc_exploring_starts",
        num_runs=NUM_RUNS,
        num_episodes=NUM_EPISODES,
        gamma=GAMMA,
        seed=SEED,
        algorithm_id=ALGORITHM_ID,
        evaluation_episodes=EVALUATION_EPISODES,
        evaluation_max_steps=EVALUATION_MAX_STEPS,
    )


if __name__ == "__main__":
    main()
