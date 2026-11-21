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

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.off_policy import run_off_policy_multistep
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/off_policy_multistep"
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
            Path("dl_utils/classical_rl/off_policy.py"),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(total=NUM_RUNS, desc="Off-policy multistep", unit="run") as progress:
        (
            errors,
            q_histories,
            counts,
            labels,
            coefficients,
            raw,
            state_offsets,
            reward_offsets,
            eval_returns,
            eval_lengths,
            eval_caps,
            seeds,
            counters,
        ) = run_off_policy_multistep(
            mdp,
            behavior,
            target_policy,
            truth_q,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            alpha=ALPHA,
            gamma=GAMMA,
            trace_decay=TRACE_DECAY,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_fragment_steps=MAX_FRAGMENT_STEPS,
            methods=METHODS,
            n_steps=N_STEPS,
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_max_steps=EVALUATION_MAX_STEPS,
            on_run_complete=progress.update,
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
