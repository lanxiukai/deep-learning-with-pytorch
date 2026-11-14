"""Retained same-data Q prediction: Expected Sarsa, n-step IS, Retrace, TB.

Historical formula reference: reading-guide commit
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc, 7.2e-multistep.md sections 5–6
(multistep IS and off-policy traces). The a9023af curriculum keeps these as
existing extensions, without a separate tutorial or implementation task.
Each behavior fragment is shared by all predictors. Freeze Q and target pi
before constructing every label, then update tables; no control-policy change
is claimed. Nonterminal sampled bootstrap includes A_L and its recorded ratio.
Output: raw fragments/labels/Q histories, exact errors, independent pi rollout,
seeds, costs and plots. CPU NumPy; no input dataset or Markdown artifacts.
"""

import time
from pathlib import Path

import numpy as np

from dl_utils.classical_rl.off_policy import expected_trace_targets, n_step_is_q_targets
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/off_policy_multistep"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 7
MAX_FRAGMENT_STEPS = 40
TARGET_RIGHT_PROBABILITY = 0.7
GAMMA = 0.95
ALPHA = 0.05
N_STEPS = 4
TRACE_DECAY = 0.8
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200
SEED = 42
ALGORITHM_ID = 5400
METHODS = ("expected_sarsa", "n_step_is", "retrace", "tree_backup")
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    if (
        min(
            NUM_RUNS,
            NUM_EPISODES,
            NUM_NONTERMINAL,
            MAX_FRAGMENT_STEPS,
            N_STEPS,
            EVALUATION_EPISODES,
            EVALUATION_MAX_STEPS,
        )
        < 1
        or not 0 < TARGET_RIGHT_PROBABILITY < 1
        or not 0 <= GAMMA < 1
        or not 0 < ALPHA <= 1
        or not 0 <= TRACE_DECAY <= 1
    ):
        raise ValueError("Invalid fixed-policy prediction configuration.")
    mdp = random_walk(NUM_NONTERMINAL)
    behavior = np.full((mdp.num_states, mdp.num_actions), 0.5)
    target_policy = np.tile(
        [1 - TARGET_RIGHT_PROBABILITY, TARGET_RIGHT_PROBABILITY], (mdp.num_states, 1)
    )
    behavior.setflags(write=False)
    target_policy.setflags(write=False)
    truth_v = exact_policy_value(mdp, target_policy, GAMMA)
    truth_q = (
        mdp.P
        * (
            mdp.rewards
            + GAMMA * (~mdp.terminal)[None, None, :] * truth_v[None, None, :]
        )
    ).sum(axis=2)
    output = create_run(
        OUTPUT_DIR,
        {
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "num_nonterminal": NUM_NONTERMINAL,
            "max_fragment_steps": MAX_FRAGMENT_STEPS,
            "target_policy": target_policy,
            "behavior_policy": behavior,
            "gamma": GAMMA,
            "alpha": ALPHA,
            "n_steps": N_STEPS,
            "lambda": TRACE_DECAY,
            "methods": METHODS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "seed": SEED,
            "curriculum_commit": CURRICULUM_COMMIT,
            "curriculum_scope": "Retained extension; no separate tutorial or implementation task",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_reference_role": "Historical formula reference for multistep IS and off-policy traces",
            "historical_theory_sections": "7.2e-multistep.md sections 5–6",
            "snapshot": "One Q snapshot per method per fragment; all labels computed before table updates; target pi fixed for whole experiment",
            "ordinary_is": "Ratios t+1..window_end INCLUDE sampled bootstrap action; true termination excludes nonexistent A_T; weights multiply the live-table error without clipping",
            "trace_targets": "Expected one-step residuals; continuation c[i+1], never current rho; TB does not read behavior probabilities",
            "seed_recipe": "Shared behavior make_rngs(seed,run,5400); independent fixed-pi evaluation id15400",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/returns.py"),
            Path("dl_utils/classical_rl/off_policy.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    errors = {name: np.empty((NUM_RUNS, NUM_EPISODES + 1)) for name in METHODS}
    q_histories = {
        name: np.zeros((NUM_RUNS, NUM_EPISODES + 1, mdp.num_states, mdp.num_actions))
        for name in METHODS
    }
    counts = {
        name: np.zeros((NUM_RUNS, mdp.num_states, mdp.num_actions), dtype=int)
        for name in METHODS
    }
    labels = {name: [] for name in METHODS}
    coefficients = {name: [] for name in METHODS}
    raw = {
        name: []
        for name in (
            "states",
            "actions",
            "behavior_probabilities",
            "rewards",
            "terminated",
            "truncated",
            "run_index",
            "length",
        )
    }
    state_offsets, reward_offsets = [0], [0]
    eval_returns = np.empty((NUM_RUNS, EVALUATION_EPISODES))
    eval_lengths, eval_caps = (
        np.empty_like(eval_returns, dtype=int),
        np.empty_like(eval_returns, dtype=bool),
    )
    seeds, counters = [], []
    for run in range(NUM_RUNS):
        started = time.perf_counter()
        action_rng, reward_rng, streams = make_rngs(SEED, run, ALGORITHM_ID)
        seeds.append({"run": run, "phase": "shared_behavior", "streams": streams})
        tables = {name: np.zeros_like(truth_q) for name in METHODS}
        run_steps, capped_fragments, max_weight = 0, 0, 0.0
        for name in METHODS:
            errors[name][run, 0] = np.sqrt(np.mean(truth_q[~mdp.terminal] ** 2))
        for episode in range(NUM_EPISODES):
            state = mdp.start_state
            states, actions, rewards, probabilities = [state], [], [], []
            terminated = False
            for _ in range(MAX_FRAGMENT_STEPS):
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                actions.append(action)
                probabilities.append(float(behavior[state, action]))
                next_state, reward, terminated = mdp.sample(state, action, reward_rng)
                states.append(next_state)
                rewards.append(reward)
                state = next_state
                if terminated:
                    break
            # Extra action is sampled but not executed; ordinary IS needs its density.
            if terminated:
                actions.append(-1)
                probabilities.append(0.0)
            else:
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                actions.append(action)
                probabilities.append(float(behavior[state, action]))
            states, actions = (
                np.asarray(states, dtype=int),
                np.asarray(actions, dtype=int),
            )
            rewards, probabilities = np.asarray(rewards), np.asarray(probabilities)
            length = len(rewards)
            run_steps += length
            capped_fragments += int(not terminated)
            for method in METHODS:
                snapshot = tables[method].copy()
                if method == "n_step_is":
                    targets, weights, _ = n_step_is_q_targets(
                        snapshot,
                        target_policy,
                        states,
                        actions,
                        rewards,
                        probabilities,
                        terminated=terminated,
                        gamma=GAMMA,
                        n_steps=N_STEPS,
                    )
                    max_weight = max(max_weight, float(weights.max()))
                    diagnostic_coefficients = weights
                else:
                    targets, _, diagnostic_coefficients = expected_trace_targets(
                        snapshot,
                        target_policy,
                        states,
                        actions,
                        rewards,
                        terminated=terminated,
                        gamma=GAMMA,
                        trace_decay=TRACE_DECAY,
                        kind="expected" if method == "expected_sarsa" else method,
                        behavior_probabilities=probabilities
                        if method == "retrace"
                        else None,
                    )
                    weights = np.ones(length)
                # Repeated pairs may update sequentially, but target labels stay frozen.
                for start in range(length):
                    pair = states[start], actions[start]
                    tables[method][pair] += (
                        ALPHA * weights[start] * (targets[start] - tables[method][pair])
                    )
                    counts[method][run][pair] += 1
                labels[method].extend(targets)
                coefficients[method].extend(diagnostic_coefficients)
                q_histories[method][run, episode + 1] = tables[method]
                errors[method][run, episode + 1] = np.sqrt(
                    np.mean(
                        (tables[method][~mdp.terminal] - truth_q[~mdp.terminal]) ** 2
                    )
                )
            raw["states"].extend(states)
            raw["actions"].extend(actions)
            raw["behavior_probabilities"].extend(probabilities)
            raw["rewards"].extend(rewards)
            for name, item in (
                ("terminated", terminated),
                ("truncated", not terminated),
                ("run_index", run),
                ("length", length),
            ):
                raw[name].append(item)
            state_offsets.append(len(raw["states"]))
            reward_offsets.append(len(raw["rewards"]))
        eval_action_rng, eval_reward_rng, streams = make_rngs(
            SEED, run, ALGORITHM_ID + 10000
        )
        seeds.append(
            {"run": run, "phase": "independent_fixed_target", "streams": streams}
        )
        for episode in range(EVALUATION_EPISODES):
            state, total = mdp.start_state, 0.0
            step, terminated = -1, False
            for step in range(EVALUATION_MAX_STEPS):
                action = int(
                    eval_action_rng.choice(mdp.num_actions, p=target_policy[state])
                )
                state, reward, terminated = mdp.sample(state, action, eval_reward_rng)
                total += GAMMA**step * reward
                if terminated:
                    break
            (
                eval_returns[run, episode],
                eval_lengths[run, episode],
                eval_caps[run, episode],
            ) = total, step + 1, not terminated
        counters.append(
            {
                "run": run,
                "unique_behavior_transitions": run_steps,
                "table_updates_per_predictor": {
                    method: int(counts[method][run].sum()) for method in METHODS
                },
                "capped_fragments": capped_fragments,
                "maximum_unclipped_is_weight": max_weight,
                "fixed_target_evaluation_steps": int(eval_lengths[run].sum()),
                "seconds": time.perf_counter() - started,
            }
        )
    np.savez_compressed(
        output / "fragments.npz",
        allow_pickle=False,
        state_offsets=state_offsets,
        reward_offsets=reward_offsets,
        **{key: np.asarray(value) for key, value in raw.items()},
    )
    np.savez_compressed(
        output / "prediction.npz",
        allow_pickle=False,
        target_policy=target_policy,
        truth_q=truth_q,
        truth_v=truth_v,
        **{f"{method}_q_history": values for method, values in q_histories.items()},
        **{f"{method}_counts": values for method, values in counts.items()},
        **{
            f"{method}_targets": np.asarray(values) for method, values in labels.items()
        },
        **{
            f"{method}_coefficients": np.asarray(values)
            for method, values in coefficients.items()
        },
    )
    np.savez_compressed(
        output / "fixed_policy_evaluation.npz",
        allow_pickle=False,
        returns=eval_returns,
        lengths=eval_lengths,
        truncated=eval_caps,
    )
    report = save_report(
        output,
        errors,
        steps=np.arange(NUM_EPISODES + 1),
        xlabel="Shared behavior fragments processed",
        ylabel="RMSE to exact Q of the fixed target policy",
        title="Off-policy multistep prediction, not a control ranking",
        name="prediction",
    )
    save_report(
        output,
        {
            "Independent fixed pi": eval_returns.mean(axis=1)[:, None],
            "Exact model reference": np.array([[truth_v[mdp.start_state]]]),
        },
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed prediction-data budget",
        ylabel="Discounted reward under the unchanged target policy",
        title="Common target-policy environment check",
        name="fixed_pi_evaluation",
    )
    write_json(output / "seeds.json", seeds)
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "curriculum_commit": CURRICULUM_COMMIT,
            "curriculum_scope": "Retained extension; no separate tutorial or implementation task",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_reference_role": "Historical formula reference for multistep IS and off-policy traces",
            "historical_theory_sections": "7.2e-multistep.md sections 5–6",
            "counters": counters,
            "all_runs_retained": True,
            "unique_behavior_transitions": sum(
                row["unique_behavior_transitions"] for row in counters
            ),
            "ending_schema": "H+1 states/actions/probabilities per fragment; final action=-1/probability0 only on true termination, otherwise a sampled unexecuted bootstrap action",
            "prediction_not_control": "Target pi never changes; independent pi rollout checks task/value semantics, while method comparison uses exact-Q error",
            "limitations": "Small tabular finite-fragment estimates; no general algorithm or variance ranking, no nonlinear convergence claim",
        },
    )
    print(output)
    print({method: row["mean"] for method, row in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
