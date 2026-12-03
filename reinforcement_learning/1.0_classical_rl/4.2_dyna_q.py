"""Compare Dyna-Q planning budgets on a deterministic 6x9 maze.

Every real step updates Q once, followed by 0, 5 or 20 updates from the learned
model. With zero planning steps the agent runs online Q-learning. Each real goal
earns +1 and starts a new episode, so cumulative reward counts goals reached.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dyna import train_dyna_q
from dl_utils.classical_rl.tabular import dyna_maze
from dl_utils.filesystem import infer_project_root, reset_dir

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/dyna_q"
NUM_RUNS = 20
REAL_STEPS = 3000
PLANNING_STEPS = (0, 5, 20)
ALPHA = 0.5
GAMMA = 0.95
EPSILON = 0.1
SEED = 42


def main():
    from dl_utils.plot.curves import save_curve

    maze = dyna_maze()
    curves = {}
    for n in PLANNING_STEPS:
        label = "Q-learning (n=0)" if n == 0 else f"Dyna-Q (n={n})"
        reward_sums = np.zeros(REAL_STEPS + 1)
        for run in tqdm(range(NUM_RUNS), desc=label, unit="run"):
            # Restart the three streams for each budget to pair runs across settings.
            action_rng, transition_rng, planning_rng = np.random.default_rng(
                [SEED, run]
            ).spawn(3)
            q = np.zeros((maze.num_states, maze.num_actions))
            reward_sums[1:] += train_dyna_q(
                maze,
                q,
                action_rng,
                transition_rng,
                planning_rng,
                real_steps=REAL_STEPS,
                planning_steps=n,
                alpha=ALPHA,
                gamma=GAMMA,
                epsilon=EPSILON,
            )
        mean_goals = reward_sums.cumsum() / NUM_RUNS
        curves[label] = mean_goals.tolist()
        print(
            f"{label} reached {mean_goals[-1]:.1f} goals on average "
            f"with {REAL_STEPS * n:,} model updates per run."
        )

    reset_dir(OUTPUT_DIR)
    path = OUTPUT_DIR / "training.png"
    save_curve(
        range(REAL_STEPS + 1),
        curves,
        path,
        xlabel="Real environment steps",
        ylabel="Mean cumulative goals reached",
        title="Dyna-Q on a fixed maze (n planning updates per real step)",
    )
    print(path)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
