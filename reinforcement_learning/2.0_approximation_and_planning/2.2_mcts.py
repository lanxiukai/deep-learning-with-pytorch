"""7.2g. Compare uniform rollout and UCT at equal model-call budgets on CPU."""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.search import finite_horizon_oracle, search_episode
from dl_utils.classical_rl.tabular import delayed_path
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/mcts"
NUM_RUNS = 12
EPISODES_PER_RUN = 8
MODEL_CALL_BUDGETS = (32, 128, 512)
HORIZON = 4
GAMMA = 0.95
UCT_EXPLORATION = 0.8
SEED = 42


def main():
    mdp = delayed_path()
    _, oracle_q = finite_horizon_oracle(mdp, HORIZON, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "runs": NUM_RUNS,
            "episodes_per_run": EPISODES_PER_RUN,
            "budgets_per_decision": MODEL_CALL_BUDGETS,
            "horizon": HORIZON,
            "gamma": GAMMA,
            "exploration": UCT_EXPLORATION,
            "seed": SEED,
            "oracle_root_q": oracle_q[HORIZON, mdp.start_state],
        },
        sources=[
            Path(__file__),
            *(
                Path(f"dl_utils/classical_rl/{name}.py")
                for name in (
                    "search",
                    "tabular",
                    "tabular_updates",
                    "experiment_support",
                )
            ),
        ],
        project_root=PROJECT_ROOT,
    )
    methods = ("rollout", "uct")
    curves = {
        method: np.empty((NUM_RUNS, len(MODEL_CALL_BUDGETS))) for method in methods
    }
    metrics = []
    for method in methods:
        for index, budget in enumerate(MODEL_CALL_BUDGETS):
            for run in tqdm(
                range(NUM_RUNS), desc=f"{method} budget={budget}", unit="run"
            ):
                # Each method gets matching initial streams and a separate real environment.
                search_rng, env_rng, _ = make_rngs(SEED, run, budget)
                episodes = [
                    search_episode(
                        mdp,
                        oracle_q,
                        HORIZON,
                        budget,
                        search_rng,
                        env_rng,
                        method=method,
                        gamma=GAMMA,
                        exploration=UCT_EXPLORATION,
                    )
                    for _ in range(EPISODES_PER_RUN)
                ]
                data = {
                    key: np.asarray([row[key] for row in episodes])
                    for key in episodes[0]
                }
                np.savez_compressed(
                    output / f"{method}_{budget}_run{run:02d}.npz",
                    allow_pickle=False,
                    **data,
                )
                curves[method][run, index] = data["optimal_root_action"].mean()
                metrics.append(
                    {
                        "method": method,
                        "budget": budget,
                        "run": run,
                        "optimal_root_action_share": curves[method][run, index],
                        "mean_discounted_return": data["discounted_return"].mean(),
                        "actual_environment_samples": data["real_steps"].sum(),
                        "simulation_model_calls": data["model_calls"].sum(),
                    }
                )
    write_json(output / "run_metrics.json", metrics)
    save_report(
        output,
        curves,
        steps=np.array(MODEL_CALL_BUDGETS),
        xlabel="Simulation model calls per real decision",
        ylabel="Optimal root-action share",
        title="Uniform rollout (largest mean) and UCT (most visits)",
        name="root_actions",
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
