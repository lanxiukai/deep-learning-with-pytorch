"""Action evaluation by sampled rollouts under a fixed uniform continuation.

Retained single-agent search extension, without a separate a9023af curriculum
task. Historical formula reference: 16ff2bc, 7.2f-planning.md sections 3–5.
Current 7.4c teaches the distinct known-rule game MCTS/AlphaZero option.

The known six-state task has a delayed stochastic prize. The exact finite-
horizon optimum is an evaluator only. Rollout evaluates its fixed continuation
policy, so increasing simulations cannot remove that policy's bias. Budgets are
hard limits on model calls per real decision, not counts of real interactions.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.search import finite_horizon_oracle, run_rollout
from dl_utils.classical_rl.tabular import delayed_path
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/search_self_play/rollout"
NUM_RUNS = 20
EPISODES_PER_RUN = 40
MODEL_CALL_BUDGETS = (0, 32, 128, 2048)
HORIZON = 4
GAMMA = 0.95
SEED = 42
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    config = {
        "num_runs": NUM_RUNS,
        "episodes_per_run": EPISODES_PER_RUN,
        "model_call_budgets_per_decision": MODEL_CALL_BUDGETS,
        "horizon": HORIZON,
        "gamma": GAMMA,
        "seed": SEED,
        "continuation_policy": "uniform random actions",
        "leaf_value": 0.0,
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained single-agent rollout extension; current 7.4c separately teaches game MCTS/AlphaZero",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md sections 3–5",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,700+budget,stream)); action=0,environment=1,simulation=2",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/classical_rl/search.py"),
        Path("dl_utils/classical_rl/tabular_updates.py"),
        Path("dl_utils/classical_rl/experiment_support.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/filesystem/directories.py"),
        Path("dl_utils/classical_rl/tabular.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    mdp = delayed_path()
    oracle_v, oracle_q = finite_horizon_oracle(mdp, HORIZON, GAMMA)
    np.savez_compressed(
        output / "task_oracle.npz",
        P=mdp.P,
        rewards=mdp.rewards,
        terminal=mdp.terminal,
        oracle_v=oracle_v,
        oracle_q=oracle_q,
    )
    curves, actions_curves, costs, streams, metrics = {}, {}, {}, [], []
    for budget in MODEL_CALL_BUDGETS:
        label = (
            "No search: uniform policy"
            if budget == 0
            else f"Rollout: at most {budget} model calls/decision"
        )
        returns = np.zeros((NUM_RUNS, EPISODES_PER_RUN))
        optimal = np.zeros_like(returns)
        model_cost = np.zeros_like(returns)
        for run_index in tqdm(
            range(NUM_RUNS), desc=f"Rollout budget={budget}", unit="run"
        ):
            seed_record, metric, arrays = run_rollout(
                mdp,
                oracle_q,
                budget,
                run_index,
                base_seed=SEED,
                episodes_per_run=EPISODES_PER_RUN,
                horizon=HORIZON,
                gamma=GAMMA,
            )
            streams.append(seed_record)
            metrics.append(metric)
            returns[run_index] = arrays["discounted_returns"]
            optimal[run_index] = arrays["optimal_root_action"]
            model_cost[run_index] = arrays["simulation_model_calls"]
            np.savez_compressed(
                output / f"budget{budget}_run{run_index:02d}.npz", **arrays
            )
        denominator = np.arange(1, EPISODES_PER_RUN + 1)
        curves[label] = returns.cumsum(axis=1) / denominator
        actions_curves[label] = optimal.cumsum(axis=1) / denominator
        costs[label] = model_cost.cumsum(axis=1)
    curves["Exact optimal expected return"] = np.full(
        (1, EPISODES_PER_RUN), oracle_v[HORIZON, mdp.start_state]
    )
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    steps = np.arange(1, EPISODES_PER_RUN + 1)
    protocol = {
        "independent_unit": "full run of fresh searches and environment samples; no training",
        "oracle": "exact backward induction; evaluation only; one deterministic reference",
        "fixed_continuation": "uniform random; differs from optimal continuation",
        "leaf": "zero at depth limit; all episodes truly terminate by horizon 4",
        "budget": "model calls per real decision; complete trajectories only; unused < remaining horizon",
        "environment_samples": "counted separately from all simulated samples",
    }
    save_report(
        output,
        curves,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Running mean discounted return",
        title="Rollout with a fixed continuation policy",
        metadata=protocol,
        name="returns",
    )
    save_report(
        output,
        actions_curves,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Running optimal root-action share",
        title="Root action quality against the exact finite-horizon oracle",
        metadata=protocol,
        name="root_actions",
    )
    save_report(
        output,
        costs,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Cumulative simulation model calls",
        title="Actual rollout cost, separate from real samples",
        metadata=protocol,
        name="model_calls",
    )
    print(f"Saved rollout records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
