"""UCT search versus uniform no-search and fixed-policy rollout on delayed_path.

Retained single-agent search extension, without a separate a9023af curriculum
task. Historical formula reference: 16ff2bc, 7.2f-planning.md sections 3–5.
Current 7.4c teaches the distinct known-rule game MCTS/AlphaZero option.

The four search stages remain explicit below: select, expand, simulate, backup.
Chance outcomes are always sampled from the known model. History-tree edges
receive their own discounted suffix returns; the real root action maximizes
visits. Each real decision starts a fresh tree with a declared model-call cap.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.search import SearchNode, finite_horizon_oracle, run_mcts
from dl_utils.classical_rl.tabular import delayed_path
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/search_self_play/mcts"
NUM_RUNS = 20
EPISODES_PER_RUN = 40
MODEL_CALL_BUDGETS = (32, 128, 2048)
HORIZON = 4
GAMMA = 0.95
UCT_EXPLORATION = 0.8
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
        "uct_exploration": UCT_EXPLORATION,
        "seed": SEED,
        "rollout_policy": "uniform actions",
        "leaf_value": 0.0,
        "root_action": "maximum visits with uniform exact ties",
        "tree_reuse": False,
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained single-agent UCT extension; current 7.4c separately teaches game MCTS/AlphaZero",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md sections 3–5",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,710+method*1000+budget,stream)); action=0,environment=1,simulation=2",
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
    methods = [("No search: uniform policy", "none", 0)] + [
        (
            f"{method.upper() if method == 'uct' else 'Rollout'}: {budget} model calls/decision",
            method,
            budget,
        )
        for budget in MODEL_CALL_BUDGETS
        for method in ("rollout", "uct")
    ]
    curves, action_curves, costs, streams, metrics = {}, {}, {}, [], []
    for label, method, budget in methods:
        returns, optimal, model_calls = (
            np.zeros((NUM_RUNS, EPISODES_PER_RUN)) for _ in range(3)
        )
        for run_index in tqdm(range(NUM_RUNS), desc=label, unit="run"):
            seed_record, metric, arrays, last_tree = run_mcts(
                mdp,
                oracle_q,
                method,
                budget,
                run_index,
                base_seed=SEED,
                episodes_per_run=EPISODES_PER_RUN,
                horizon=HORIZON,
                gamma=GAMMA,
                uct_exploration=UCT_EXPLORATION,
            )
            streams.append(seed_record)
            metrics.append(metric)
            returns[run_index] = arrays["discounted_returns"]
            optimal[run_index] = arrays["optimal_root_action"]
            model_calls[run_index] = arrays["simulation_model_calls"]
            np.savez_compressed(
                output / f"{method}_{budget}_run{run_index:02d}.npz", **arrays
            )
            if last_tree is not None:
                # Preserve the complete final decision tree as a compact node table.
                pending: list[tuple[tuple[tuple[int, int], ...], SearchNode]] = [
                    ((), last_tree)
                ]
                tree_rows = []
                while pending:
                    history, node = pending.pop()
                    tree_rows.append(
                        {
                            "history": history,
                            "state": node.state,
                            "visits": node.visits,
                            "edge_visits": node.edge_visits,
                            "edge_returns": node.edge_returns,
                        }
                    )
                    pending.extend(
                        (history + (key,), child)
                        for key, child in node.children.items()
                    )
                write_json(
                    output / f"uct_{budget}_run{run_index:02d}_final_tree.json",
                    tree_rows,
                )
        denominator = np.arange(1, EPISODES_PER_RUN + 1)
        curves[label] = returns.cumsum(axis=1) / denominator
        action_curves[label] = optimal.cumsum(axis=1) / denominator
        costs[label] = model_calls.cumsum(axis=1)
    curves["Exact optimal expected return"] = np.full(
        (1, EPISODES_PER_RUN), oracle_v[HORIZON, mdp.start_state]
    )
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    steps = np.arange(1, EPISODES_PER_RUN + 1)
    protocol = {
        "oracle": "exact finite-horizon backward induction; evaluator only; deterministic one-row reference",
        "independent_unit": "full run of search/evaluation episodes; no learned global policy",
        "chance": "successors sampled, never selected by maximizing their rewards",
        "backup": "discounted suffix from each edge depth",
        "root_decision": "maximum visits for UCT; maximum sample mean for rollout",
        "budget": "hard cap per real decision; complete trajectories, unused < remaining depth",
        "tree": "fresh history tree every real decision; no state merging",
        "leaf": "zero; terminal removes continuation; depth 4 covers the task",
    }
    save_report(
        output,
        curves,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Running mean discounted return",
        title="Action-time search on a delayed stochastic path",
        metadata=protocol,
        name="returns",
    )
    save_report(
        output,
        action_curves,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Running optimal root-action share",
        title="UCT versus fixed-policy rollout: exact root-action check",
        metadata=protocol,
        name="root_actions",
    )
    save_report(
        output,
        costs,
        steps=steps,
        xlabel="Evaluation episodes per independent run",
        ylabel="Cumulative simulation model calls",
        title="Search compute, separate from actual action samples",
        metadata=protocol,
        name="model_calls",
    )
    print(f"Saved MCTS records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
