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

from dl_utils.classical_rl.policies import random_argmax
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.search import (
    SearchNode,
    backup,
    delayed_path,
    finite_horizon_oracle,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/mcts"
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
        Path("dl_utils/classical_rl/policies.py"),
        Path("dl_utils/classical_rl/randomness.py"),
        Path("dl_utils/training/experiment_reporting.py"),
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
        for run_index in range(NUM_RUNS):
            method_id = {"none": 0, "rollout": 1, "uct": 2}[method]
            algorithm_id = 710 + method_id * 1000 + budget
            action_rng, environment_rng, stream = make_rngs(
                SEED, run_index, algorithm_id
            )
            sequence = np.random.SeedSequence(
                SEED, spawn_key=(run_index, algorithm_id, 2)
            )
            simulation_rng = np.random.default_rng(sequence)
            streams.append(
                {
                    "method": method,
                    "budget": budget,
                    "run": run_index,
                    **stream,
                    "simulation": sequence.state,
                }
            )
            root_actions, actual_steps, simulations = (
                np.zeros(EPISODES_PER_RUN, dtype=int) for _ in range(3)
            )
            root_visits = np.zeros((EPISODES_PER_RUN, mdp.num_actions), dtype=int)
            root_returns = np.zeros((EPISODES_PER_RUN, mdp.num_actions))
            last_tree = None
            for episode in range(EPISODES_PER_RUN):
                state, episode_return, calls, simulation_count = (
                    mdp.start_state,
                    0.0,
                    0,
                    0,
                )
                for real_depth in range(HORIZON):
                    remaining = HORIZON - real_depth
                    decision_calls = 0
                    root = SearchNode(state, mdp.num_actions)
                    if method == "uct":
                        # Reserve a whole remaining-depth trajectory before a new simulation.
                        while decision_calls + remaining <= budget:
                            node, simulated_state, depth, done = root, state, 0, False
                            path = []
                            # Selection: UCT chooses actions; the model samples chance outcomes.
                            while depth < remaining and not done:
                                action = node.select_uct(action_rng, UCT_EXPLORATION)
                                next_state, reward, done = mdp.sample(
                                    simulated_state, action, simulation_rng
                                )
                                decision_calls += 1
                                path.append((node, action, reward))
                                depth += 1
                                key = (action, next_state)
                                if key not in node.children:
                                    # Expansion: a sampled outcome creates a new history child.
                                    node.children[key] = SearchNode(
                                        next_state, mdp.num_actions
                                    )
                                    node = node.children[key]
                                    simulated_state = next_state
                                    break
                                node = node.children[key]
                                simulated_state = next_state
                            # Simulation: the same fixed uniform rollout used by the baseline.
                            suffix, discount = 0.0, 1.0
                            while depth < remaining and not done:
                                action = int(simulation_rng.integers(mdp.num_actions))
                                simulated_state, reward, done = mdp.sample(
                                    simulated_state, action, simulation_rng
                                )
                                decision_calls += 1
                                suffix += discount * reward
                                discount *= GAMMA
                                depth += 1
                            # Backup: G_k = r_(k+1) + gamma*G_(k+1), separately at each edge.
                            backup(path, gamma=GAMMA, leaf_value=suffix)
                            simulation_count += 1
                        action = root.root_action(action_rng)
                        last_tree = root
                    elif method == "rollout":
                        counts, totals = (
                            np.zeros(mdp.num_actions, dtype=int),
                            np.zeros(mdp.num_actions),
                        )
                        completed = 0
                        while decision_calls + remaining <= budget:
                            first_action = completed % mdp.num_actions
                            simulated_state, value, discount = state, 0.0, 1.0
                            for depth in range(remaining):
                                simulated_action = (
                                    first_action
                                    if depth == 0
                                    else int(simulation_rng.integers(mdp.num_actions))
                                )
                                simulated_state, reward, done = mdp.sample(
                                    simulated_state, simulated_action, simulation_rng
                                )
                                decision_calls += 1
                                value += discount * reward
                                discount *= GAMMA
                                if done:
                                    break
                            counts[first_action] += 1
                            totals[first_action] += value
                            completed += 1
                        action = random_argmax(
                            totals / np.maximum(counts, 1), action_rng
                        )
                        root.edge_visits[:], root.edge_returns[:] = counts, totals
                        simulation_count += completed
                    else:
                        action = int(action_rng.integers(mdp.num_actions))
                    if real_depth == 0:
                        root_actions[episode] = action
                        root_visits[episode], root_returns[episode] = (
                            root.edge_visits,
                            root.edge_returns,
                        )
                        optimal[run_index, episode] = float(
                            oracle_q[HORIZON, state, action]
                            == oracle_q[HORIZON, state].max()
                        )
                    calls += decision_calls
                    state, reward, done = mdp.sample(state, action, environment_rng)
                    episode_return += GAMMA**real_depth * reward
                    actual_steps[episode] += 1
                    if done:
                        break
                returns[run_index, episode], model_calls[run_index, episode] = (
                    episode_return,
                    calls,
                )
                simulations[episode] = simulation_count
            metrics.append(
                {
                    "method": method,
                    "budget": budget,
                    "run": run_index,
                    "mean_discounted_return": returns[run_index].mean(),
                    "optimal_root_action_share": optimal[run_index].mean(),
                    "actual_environment_samples": actual_steps.sum(),
                    "simulation_model_calls": model_calls[run_index].sum(),
                    "completed_simulations": simulations.sum(),
                }
            )
            np.savez_compressed(
                output / f"{method}_{budget}_run{run_index:02d}.npz",
                discounted_returns=returns[run_index],
                optimal_root_action=optimal[run_index],
                root_actions=root_actions,
                root_edge_visits=root_visits,
                root_edge_returns=root_returns,
                actual_steps=actual_steps,
                simulation_model_calls=model_calls[run_index],
                completed_simulations=simulations,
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
