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

from dl_utils.classical_rl.policies import random_argmax
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.search import delayed_path, finite_horizon_oracle
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/rollout"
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
        for run_index in range(NUM_RUNS):
            algorithm_id = 700 + budget
            action_rng, environment_rng, stream = make_rngs(
                SEED, run_index, algorithm_id
            )
            sequence = np.random.SeedSequence(
                SEED, spawn_key=(run_index, algorithm_id, 2)
            )
            simulation_rng = np.random.default_rng(sequence)
            streams.append(
                {
                    "budget": budget,
                    "run": run_index,
                    **stream,
                    "simulation": sequence.state,
                }
            )
            root_actions, actual_steps, simulations = (
                np.zeros(EPISODES_PER_RUN, dtype=int),
                np.zeros(EPISODES_PER_RUN, dtype=int),
                np.zeros(EPISODES_PER_RUN, dtype=int),
            )
            root_scores = np.zeros((EPISODES_PER_RUN, mdp.num_actions))
            for episode in range(EPISODES_PER_RUN):
                state, episode_return, calls, completed_simulations = (
                    mdp.start_state,
                    0.0,
                    0,
                    0,
                )
                for real_depth in range(HORIZON):
                    remaining = HORIZON - real_depth
                    counts, totals = (
                        np.zeros(mdp.num_actions, dtype=int),
                        np.zeros(mdp.num_actions),
                    )
                    decision_calls = 0
                    if budget:
                        # Round-robin first actions; every continuation uses the same fixed policy.
                        while decision_calls + remaining <= budget:
                            first_action = completed_simulations % mdp.num_actions
                            simulated_state, simulated_return, discount = (
                                state,
                                0.0,
                                1.0,
                            )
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
                                simulated_return += discount * reward
                                discount *= GAMMA
                                if done:
                                    break
                            counts[first_action] += 1
                            totals[first_action] += simulated_return
                            completed_simulations += 1
                        scores = totals / np.maximum(counts, 1)
                        action = random_argmax(scores, action_rng)
                    else:
                        scores = np.zeros(mdp.num_actions)
                        action = int(action_rng.integers(mdp.num_actions))
                    if real_depth == 0:
                        root_actions[episode], root_scores[episode] = action, scores
                        optimal[run_index, episode] = float(
                            oracle_q[HORIZON, state, action]
                            == oracle_q[HORIZON, state].max()
                        )
                    calls += decision_calls
                    # Only this sample is a real environment interaction.
                    state, reward, done = mdp.sample(state, action, environment_rng)
                    episode_return += GAMMA**real_depth * reward
                    actual_steps[episode] += 1
                    if done:
                        break
                returns[run_index, episode] = episode_return
                model_cost[run_index, episode] = calls
                simulations[episode] = completed_simulations
            metrics.append(
                {
                    "budget": budget,
                    "run": run_index,
                    "mean_discounted_return": returns[run_index].mean(),
                    "optimal_root_action_share": optimal[run_index].mean(),
                    "actual_environment_samples": actual_steps.sum(),
                    "simulation_model_calls": model_cost[run_index].sum(),
                    "completed_rollouts": simulations.sum(),
                }
            )
            np.savez_compressed(
                output / f"budget{budget}_run{run_index:02d}.npz",
                discounted_returns=returns[run_index],
                optimal_root_action=optimal[run_index],
                root_actions=root_actions,
                root_scores=root_scores,
                actual_steps=actual_steps,
                simulation_model_calls=model_cost[run_index],
                completed_rollouts=simulations,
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
