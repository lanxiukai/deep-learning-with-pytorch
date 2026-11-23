"""Estimate both root actions with round-robin rollouts on the delayed path."""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.tabular import delayed_path
from dl_utils.classical_rl.tabular_updates import discounted_target
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/rollout"
MODEL_CALL_BUDGET = 128
HORIZON = 4
GAMMA = 0.95
SEED = 42


def uniform_rollout(mdp, start_state, horizon, budget, rng, *, gamma):
    """Cycle through first actions and estimate each mean from completed rollouts."""
    if horizon < 1 or budget < 0:
        raise ValueError(
            "Expected a positive horizon and a nonnegative model-call budget."
        )
    visits = np.zeros(mdp.num_actions, dtype=int)
    total_returns = np.zeros(mdp.num_actions)
    state, first_action = start_state, 0
    rewards = []
    for _ in range(budget):
        action = first_action if not rewards else int(rng.integers(mdp.num_actions))
        state, reward, terminated = mdp.sample(state, action, rng)
        rewards.append(reward)
        if terminated or len(rewards) == horizon:
            visits[first_action] += 1
            total_returns[first_action] += discounted_target(rewards, gamma)
            first_action = (first_action + 1) % mdp.num_actions
            state = start_state
            rewards.clear()

    means = np.divide(
        total_returns, visits, out=np.full(mdp.num_actions, -np.inf), where=visits > 0
    )
    root_action = (
        int(means.argmax()) if visits.any() else int(rng.integers(mdp.num_actions))
    )
    edges = [
        {
            "action": action,
            "visits": int(visits[action]),
            "total_return": float(total_returns[action]),
            "mean_return": float(means[action]) if visits[action] else None,
        }
        for action in range(mdp.num_actions)
    ]
    return {"model_calls": budget, "edges": edges, "root_action": root_action}


def main():
    mdp = delayed_path()
    result = uniform_rollout(
        mdp,
        mdp.start_state,
        HORIZON,
        MODEL_CALL_BUDGET,
        np.random.default_rng(SEED),
        gamma=GAMMA,
    )
    output = create_run(
        OUTPUT_DIR,
        {
            "model_call_budget": MODEL_CALL_BUDGET,
            "horizon": HORIZON,
            "gamma": GAMMA,
            "seed": SEED,
        },
        sources=[
            Path(__file__),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    write_json(output / "root.json", result)
    print(
        f"Root action {result['root_action']} after {result['model_calls']} model calls. "
        f"Edge statistics in {output / 'root.json'}"
    )
    return output


if __name__ == "__main__":
    main()
