"""Action eligibility traces: Sarsa(0)/Sarsa(lambda), Q-learning/Watkins Q(lambda).

Current reading at a9023af: 7.2e-multistep.md section 4.3 covers mainline
Sarsa(lambda). Watkins Q(lambda) remains an existing extension; its historical
formula reference is 16ff2bc, 7.2e-multistep.md section 6.1. Retaining that
comparison does not add a curriculum task.
Input: one Cliff Walking task and explicit CPU budgets. Output:
raw trajectories, final tables, independent frozen-policy evaluation and plots.
No data dependency. Conventional online traces do not claim frozen-forward
step equivalence. Sample the next action before updating, and carry that action.
"""

import time
from pathlib import Path

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import cliff_walking, exact_policy_value
from dl_utils.classical_rl.tabular_updates import advance_action_trace
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/sarsa_lambda"
NUM_RUNS = 20
NUM_EPISODES = 200
MAX_EPISODE_STEPS = 300
ROWS = 4
COLS = 6
GAMMA = 0.99
ALPHA = 0.05
EPSILON = 0.1
TRACE_DECAY = 0.7
EVALUATION_EPISODES = 20
EVALUATION_MAX_STEPS = 100
SEED = 42
METHODS = {
    "sarsa_0": ("sampled", 0.0, 5300),
    "sarsa_lambda": ("sampled", TRACE_DECAY, 5301),
    "q_learning": ("maximum", 0.0, 5302),
    "watkins_q_lambda": ("maximum", TRACE_DECAY, 5303),
}
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    if (
        min(
            NUM_RUNS,
            NUM_EPISODES,
            MAX_EPISODE_STEPS,
            EVALUATION_EPISODES,
            EVALUATION_MAX_STEPS,
        )
        < 1
        or not 0 <= GAMMA < 1
        or not 0 < ALPHA <= 1
        or not 0 <= EPSILON <= 1
        or any(not 0 <= decay <= 1 for _, decay, _ in METHODS.values())
    ):
        raise ValueError("Invalid control, trace or evaluation configuration.")
    mdp = cliff_walking(ROWS, COLS)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "cliff_walking",
            "rows": ROWS,
            "cols": COLS,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "gamma": GAMMA,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "methods": METHODS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "seed": SEED,
            "theory_commit": THEORY_COMMIT,
            "theory_reference_role": "Current Sarsa(lambda) curriculum; retained extensions use separate historical references",
            "theory_sections": "7.2e-multistep.md section 4.3: Sarsa(lambda)",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2e-multistep.md section 6.1: Watkins Q(lambda)",
            "historical_theory_reference_role": "Historical formula reference for the retained Watkins comparison; not a curriculum task",
            "trace_convention": "Decay then accumulate current pair; Watkins cuts only AFTER current error update when its sampled successor is not an exact old-Q maximizer; reset clears traces",
            "seed_recipe": "make_rngs(seed,run,method_id); independent evaluation method_id+10000",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    training, evaluation, exact_scores, tables, episode_logs, seeds, counters = (
        {},
        {},
        {},
        {},
        {},
        [],
        [],
    )
    for method, (bootstrap_kind, decay, method_id) in METHODS.items():
        scores = np.empty((NUM_RUNS, NUM_EPISODES))
        lengths, caps = (
            np.empty_like(scores, dtype=int),
            np.empty_like(scores, dtype=bool),
        )
        eval_scores = np.empty((NUM_RUNS, EVALUATION_EPISODES))
        eval_lengths, eval_caps = (
            np.empty_like(eval_scores, dtype=int),
            np.empty_like(eval_scores, dtype=bool),
        )
        exact = np.empty((NUM_RUNS, 1))
        final_q, final_counts = [], []
        raw = {
            name: []
            for name in (
                "states",
                "actions",
                "rewards",
                "next_states",
                "next_actions",
                "terminated",
                "truncated",
                "behavior_probability",
                "next_behavior_probability",
                "next_action_greedy",
                "delta",
                "trace_l1_before_cut",
                "trace_cut",
            )
        }
        offsets = [0]
        for run in range(NUM_RUNS):
            started = time.perf_counter()
            action_rng, reward_rng, streams = make_rngs(SEED, run, method_id)
            seeds.append(
                {"method": method, "run": run, "phase": "learning", "streams": streams}
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            visits = np.zeros_like(q, dtype=int)
            cuts = 0
            for episode in range(NUM_EPISODES):
                state = mdp.start_state
                probabilities = epsilon_greedy_probabilities(q[state], EPSILON)
                action = int(action_rng.choice(mdp.num_actions, p=probabilities))
                behavior_probability = probabilities[action]
                traces, total = np.zeros_like(q), 0.0
                step, terminated, truncated = -1, False, False
                for step in range(MAX_EPISODE_STEPS):
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    if terminated:
                        next_action, next_probability, greedy_next = -1, 0.0, True
                        target = reward
                    else:
                        probabilities = epsilon_greedy_probabilities(
                            q[next_state], EPSILON
                        )
                        next_action = int(
                            action_rng.choice(mdp.num_actions, p=probabilities)
                        )
                        next_probability = probabilities[next_action]
                        greedy_next = bool(
                            q[next_state, next_action] == q[next_state].max()
                        )
                        bootstrap = (
                            q[next_state, next_action]
                            if bootstrap_kind == "sampled"
                            else q[next_state].max()
                        )
                        target = reward + GAMMA * bootstrap
                    delta = target - q[state, action]
                    advance_action_trace(traces, state, action, GAMMA, decay)
                    q += ALPHA * delta * traces
                    visits[state, action] += 1
                    trace_size = float(np.abs(traces).sum())
                    cut = bootstrap_kind == "maximum" and decay > 0 and not greedy_next
                    if cut:
                        traces.fill(0.0)
                        cuts += 1
                    truncated = step + 1 == MAX_EPISODE_STEPS and not terminated
                    for name, item in zip(
                        raw,
                        (
                            state,
                            action,
                            reward,
                            next_state,
                            next_action,
                            terminated,
                            truncated,
                            behavior_probability,
                            next_probability,
                            greedy_next,
                            delta,
                            trace_size,
                            cut,
                        ),
                    ):
                        raw[name].append(item)
                    total += reward
                    if terminated or truncated:
                        break
                    state, action, behavior_probability = (
                        next_state,
                        next_action,
                        next_probability,
                    )
                scores[run, episode], lengths[run, episode], caps[run, episode] = (
                    total,
                    step + 1,
                    truncated,
                )
                offsets.append(len(raw["actions"]))
            frozen_policy = epsilon_greedy_probabilities(q, 0.0)
            exact[run, 0] = exact_policy_value(mdp, frozen_policy, GAMMA)[
                mdp.start_state
            ]
            eval_action_rng, eval_reward_rng, streams = make_rngs(
                SEED, run, method_id + 10000
            )
            seeds.append(
                {
                    "method": method,
                    "run": run,
                    "phase": "frozen_evaluation",
                    "streams": streams,
                }
            )
            for episode in range(EVALUATION_EPISODES):
                state, total = mdp.start_state, 0.0
                step, terminated = -1, False
                for step in range(EVALUATION_MAX_STEPS):
                    action = int(
                        eval_action_rng.choice(mdp.num_actions, p=frozen_policy[state])
                    )
                    state, reward, terminated = mdp.sample(
                        state, action, eval_reward_rng
                    )
                    total += reward
                    if terminated:
                        break
                (
                    eval_scores[run, episode],
                    eval_lengths[run, episode],
                    eval_caps[run, episode],
                ) = total, step + 1, not terminated
            final_q.append(q.copy())
            final_counts.append(visits.copy())
            counters.append(
                {
                    "method": method,
                    "run": run,
                    "environment_steps": int(lengths[run].sum()),
                    "table_updates": int(visits.sum()),
                    "trace_cuts": cuts,
                    "evaluation_steps": int(eval_lengths[run].sum()),
                    "seconds": time.perf_counter() - started,
                }
            )
        np.savez_compressed(
            output / f"{method}_trajectories.npz",
            allow_pickle=False,
            offsets=np.asarray(offsets),
            **{key: np.asarray(value) for key, value in raw.items()},
        )
        training[method], evaluation[method], exact_scores[method] = (
            scores,
            eval_scores.mean(axis=1)[:, None],
            exact,
        )
        tables[f"{method}_q"], tables[f"{method}_counts"] = (
            np.asarray(final_q),
            np.asarray(final_counts),
        )
        for name, values in (
            ("lengths", lengths),
            ("truncated", caps),
            ("evaluation_returns", eval_scores),
            ("evaluation_lengths", eval_lengths),
            ("evaluation_truncated", eval_caps),
        ):
            episode_logs[f"{method}_{name}"] = values
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **episode_logs)
    save_report(
        output,
        training,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Learning episodes or capped fragments",
        ylabel="Observed undiscounted reward",
        title="Sarsa and Watkins action eligibility traces",
        name="training",
    )
    report = save_report(
        output,
        evaluation,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training episode budget",
        ylabel="Fresh frozen-policy observed reward prefix",
        title="Action traces: independent full learning runs",
        name="evaluation",
    )
    save_report(
        output,
        exact_scores,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training episode budget",
        ylabel="Exact discounted frozen-policy start value",
        title="Separate model-based evaluation reference",
        name="exact_evaluation",
    )
    write_json(output / "seeds.json", seeds)
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_commit": THEORY_COMMIT,
            "theory_reference_role": "Current Sarsa(lambda) curriculum; retained extensions use separate historical references",
            "theory_sections": "7.2e-multistep.md section 4.3: Sarsa(lambda)",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2e-multistep.md section 6.1: Watkins Q(lambda)",
            "historical_theory_reference_role": "Historical formula reference for the retained Watkins comparison; not a curriculum task",
            "counters": counters,
            "all_runs_retained": True,
            "training_caps": {
                method: int(episode_logs[f"{method}_truncated"].sum())
                for method in METHODS
            },
            "evaluation_caps": {
                method: int(episode_logs[f"{method}_evaluation_truncated"].sum())
                for method in METHODS
            },
            "updates_equal_transitions": all(
                row["environment_steps"] == row["table_updates"] for row in counters
            ),
            "interpretation": "Learning return, finite evaluation prefix and exact discounted policy value are separate metrics; no general ranking.",
        },
    )
    print(output)
    print({method: row["mean"] for method, row in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
