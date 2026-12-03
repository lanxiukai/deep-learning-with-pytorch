"""Compare round-robin rollout and UCT at equal transition budgets.

On the delayed path, exiting pays immediately. Advancing can earn a larger
prize after three more decisions. A uniform continuation often exits early.
The plot measures the recommended first action against exact backward induction.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from dl_utils.classical_rl.dynamic_programming import bellman_backup
from dl_utils.classical_rl.tabular import TabularMDP, action_model
from dl_utils.filesystem import infer_project_root
from dl_utils.plot.curves import save_curve
from dl_utils.tree_search.planning import search_root

OUTPUT_DIR = infer_project_root() / "output/rl/search_and_self_play/mcts"
MODEL_CALL_BUDGETS = (16, 64, 256, 1024)
NUM_RUNS = 32
HORIZON = 4
GAMMA = 0.95
EXPLORATION = 1.0
SEED = 42


def delayed_path() -> TabularMDP:
    """Actions are exit (0) and advance (1). States 4 and 5 are terminal."""
    transitions = np.zeros((6, 2, 6))
    rewards = np.zeros_like(transitions)
    transitions[:4, 0, 4] = 1
    rewards[:4, 0, 4] = (0.65, 0.25, 0.25, 0.4)
    for state in range(3):
        transitions[state, 1, state + 1] = 1
    transitions[3, 1, 4:] = (0.75, 0.25)
    rewards[3, 1, 4] = 1.6
    transitions[4, :, 4] = transitions[5, :, 5] = 1
    return TabularMDP(transitions, rewards, terminal=np.arange(6) >= 4)


def main(output_dir=OUTPUT_DIR, seed=SEED):
    mdp = delayed_path()
    model = action_model(mdp, GAMMA)
    q = np.zeros((mdp.num_states, mdp.num_actions))
    for _ in range(HORIZON):
        q = bellman_backup(*model, q.max(axis=1))
    root_q = q[mdp.start_state]
    print(f"Exact root values: exit {root_q[0]:.4f}, advance {root_q[1]:.4f}")

    curves = {}
    for method, label in (("rollout", "Uniform rollout"), ("uct", "UCT")):
        losses = []
        for budget in MODEL_CALL_BUDGETS:
            actions = []
            for run in range(NUM_RUNS):
                action, _ = search_root(
                    mdp,
                    mdp.start_state,
                    np.random.default_rng([seed, run]),
                    method=method,
                    model_calls=budget,
                    horizon=HORIZON,
                    gamma=GAMMA,
                    exploration=EXPLORATION,
                )
                assert action is not None  # The initial state is nonterminal.
                actions.append(action)
            losses.append(float((root_q.max() - root_q[actions]).mean()))
            print(
                f"{method:7s} {budget:4d} calls: advance in {actions.count(1)}/{NUM_RUNS} runs"
            )
        curves[label] = losses

    output_dir.mkdir(parents=True, exist_ok=True)
    save_curve(
        MODEL_CALL_BUDGETS,
        curves,
        output_dir / "root_value_loss.png",
        csv_path=output_dir / "root_value_loss.csv",
        xlabel="Model transitions per decision",
        ylabel="Mean value loss of the recommended root action",
        title="Uniform rollout (highest mean) and UCT (most visits)",
    )
    print(output_dir)
    return output_dir


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
