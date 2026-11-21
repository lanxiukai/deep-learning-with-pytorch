"""7.2g. Estimate both root actions with round-robin rollouts on the delayed path."""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.search import search_root
from dl_utils.classical_rl.tabular import delayed_path
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/rollout"
MODEL_CALL_BUDGET = 128
HORIZON = 4
GAMMA = 0.95
SEED = 42


def main():
    mdp = delayed_path()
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
            Path("dl_utils/classical_rl/search.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    action, root, calls = search_root(
        mdp,
        mdp.start_state,
        HORIZON,
        MODEL_CALL_BUDGET,
        np.random.default_rng(SEED),
        method="rollout",
        gamma=GAMMA,
    )
    rows = [
        {
            "action": a,
            "visits": n,
            "total_return": w,
            "mean_return": w / n if n else None,
        }
        for a, (n, w) in enumerate(
            zip(root.edge_visits, root.edge_returns, strict=True)
        )
    ]
    result = {"model_calls": calls, "edges": rows, "root_action": action}
    write_json(output / "root.json", result)
    print(
        f"Root action {action} after {calls} model calls. Edge statistics in {output / 'root.json'}"
    )
    return output


if __name__ == "__main__":
    main()
