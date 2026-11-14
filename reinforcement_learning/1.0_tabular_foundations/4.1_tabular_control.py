"""Sarsa, Expected Sarsa, Q-learning and Double Q on the same cliff MDP.

Input: cliff contact resets without terminating; fixed episode and step caps.
Output: per-run exploratory returns, budgets, final tables and fresh frozen
greedy evaluation. Prerequisites: locked CPU NumPy/Matplotlib environment.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities, random_argmax
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/tabular_control"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 12
ALPHA = 0.5
GAMMA = 1.0
EPSILON = 0.1
SEED = 42
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200
METHOD_IDS = {
    "sarsa": 4100,
    "expected_sarsa": 4101,
    "q_learning": 4102,
    "double_q": 4103,
}


def main():
    for name, value in (
        ("NUM_RUNS", NUM_RUNS),
        ("NUM_EPISODES", NUM_EPISODES),
        ("MAX_EPISODE_STEPS", MAX_EPISODE_STEPS),
        ("EVALUATION_EPISODES", EVALUATION_EPISODES),
        ("EVALUATION_MAX_STEPS", EVALUATION_MAX_STEPS),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(GAMMA) or not 0 <= GAMMA <= 1:
        raise ValueError("GAMMA must lie in [0, 1].")
    if not np.isfinite(ALPHA) or not 0 < ALPHA <= 1:
        raise ValueError("ALPHA must lie in (0, 1].")
    if not np.isfinite(EPSILON) or not 0 <= EPSILON <= 1:
        raise ValueError("EPSILON must lie in [0, 1].")
    mdp = cliff_walking(ROWS, COLS)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "cliff_walking",
            "rows": ROWS,
            "cols": COLS,
            "cliff_semantics": "Reward -100 and reset to start, not terminal; other steps -1",
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "budget_comparison": "Same episode caps; actual environment-step counts are recorded, not assumed equal",
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "seed_recipe": {
                "entropy": SEED,
                "method_ids": METHOD_IDS,
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    returns = {name: np.empty((NUM_RUNS, NUM_EPISODES)) for name in METHOD_IDS}
    lengths = {
        name: np.empty((NUM_RUNS, NUM_EPISODES), dtype=int) for name in METHOD_IDS
    }
    truncations = {
        name: np.zeros((NUM_RUNS, NUM_EPISODES), dtype=bool) for name in METHOD_IDS
    }
    last_states = {
        name: np.empty((NUM_RUNS, NUM_EPISODES), dtype=int) for name in METHOD_IDS
    }
    evaluation = {
        name: np.empty((NUM_RUNS, EVALUATION_EPISODES)) for name in METHOD_IDS
    }
    eval_truncated = {
        name: np.empty((NUM_RUNS, EVALUATION_EPISODES), dtype=bool)
        for name in METHOD_IDS
    }
    tables, seeds = {}, []
    for method, method_id in METHOD_IDS.items():
        for run in range(NUM_RUNS):
            action_rng, reward_rng, streams = make_rngs(SEED, run, method_id)
            seeds.append(
                {
                    "method": method,
                    "run_index": run,
                    "phase": "training",
                    "streams": streams,
                }
            )
            q_a = np.zeros((mdp.num_states, mdp.num_actions))
            q_b = np.zeros_like(q_a)
            counts = np.zeros_like(q_a, dtype=int)
            for episode in range(NUM_EPISODES):
                state, score, terminated = mdp.start_state, 0.0, False
                # Sarsa must carry the action sampled before its preceding update.
                action = (
                    int(
                        action_rng.choice(
                            mdp.num_actions,
                            p=epsilon_greedy_probabilities(q_a[state], EPSILON),
                        )
                    )
                    if method == "sarsa"
                    else 0
                )
                action_to_carry = action
                episode_length = 0
                for time in range(MAX_EPISODE_STEPS):
                    episode_length += 1
                    if method != "sarsa":
                        behavior_values = (
                            q_a[state] + q_b[state]
                            if method == "double_q"
                            else q_a[state]
                        )
                        action = int(
                            action_rng.choice(
                                mdp.num_actions,
                                p=epsilon_greedy_probabilities(
                                    behavior_values, EPSILON
                                ),
                            )
                        )
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    if method == "sarsa":
                        next_action = (
                            0
                            if terminated
                            else int(
                                action_rng.choice(
                                    mdp.num_actions,
                                    p=epsilon_greedy_probabilities(
                                        q_a[next_state], EPSILON
                                    ),
                                )
                            )
                        )
                        target = reward + GAMMA * (
                            0.0 if terminated else q_a[next_state, next_action]
                        )
                        q_a[state, action] += ALPHA * (target - q_a[state, action])
                        action_to_carry = next_action
                    elif method == "expected_sarsa":
                        probabilities = epsilon_greedy_probabilities(
                            q_a[next_state], EPSILON
                        )
                        target = reward + GAMMA * (
                            0.0 if terminated else probabilities @ q_a[next_state]
                        )
                        q_a[state, action] += ALPHA * (target - q_a[state, action])
                    elif method == "q_learning":
                        target = reward + GAMMA * (
                            0.0 if terminated else q_a[next_state].max()
                        )
                        q_a[state, action] += ALPHA * (target - q_a[state, action])
                    else:
                        # Select with the table being updated, evaluate with the
                        # other unchanged table. The coin is independent of reward.
                        update, other = (
                            (q_a, q_b) if action_rng.random() < 0.5 else (q_b, q_a)
                        )
                        next_action = (
                            0
                            if terminated
                            else random_argmax(update[next_state], action_rng)
                        )
                        target = reward + GAMMA * (
                            0.0 if terminated else other[next_state, next_action]
                        )
                        update[state, action] += ALPHA * (
                            target - update[state, action]
                        )
                    counts[state, action] += 1
                    score += reward
                    state = next_state
                    if method == "sarsa":
                        action = action_to_carry
                    if terminated:
                        break
                returns[method][run, episode] = score
                lengths[method][run, episode] = episode_length
                truncations[method][run, episode] = not terminated
                last_states[method][run, episode] = state
            behavior_values = q_a + q_b if method == "double_q" else q_a
            frozen = epsilon_greedy_probabilities(behavior_values, 0.0)
            for key, value in (
                ("q_a", q_a),
                ("q_b", q_b),
                ("counts", counts),
                ("greedy_policy", frozen),
            ):
                tables.setdefault(f"{method}_{key}", []).append(value.copy())
            eval_actions, eval_rewards, streams = make_rngs(
                SEED, run, method_id + 10000
            )
            seeds.append(
                {
                    "method": method,
                    "run_index": run,
                    "phase": "frozen_evaluation",
                    "streams": streams,
                }
            )
            for episode in range(EVALUATION_EPISODES):
                state, score, terminated = mdp.start_state, 0.0, False
                for time in range(EVALUATION_MAX_STEPS):
                    action = int(eval_actions.choice(mdp.num_actions, p=frozen[state]))
                    state, reward, terminated = mdp.sample(state, action, eval_rewards)
                    score += reward
                    if terminated:
                        break
                evaluation[method][run, episode] = score
                eval_truncated[method][run, episode] = not terminated
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    episode_arrays = {}
    for method in METHOD_IDS:
        for label, source in (
            ("lengths", lengths),
            ("truncated", truncations),
            ("last_states", last_states),
            ("evaluation_returns", evaluation),
            ("evaluation_truncated", eval_truncated),
        ):
            episode_arrays[f"{method}_{label}"] = source[method]
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **episode_arrays)
    write_json(output / "seeds.json", seeds)
    save_report(
        output,
        returns,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Undiscounted observed reward (prefix at cutoff)",
        title="Exploratory cliff learning",
        name="training",
    )
    save_report(
        output,
        {name: values.cumsum(axis=1) for name, values in lengths.items()},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title="Recorded interaction budgets",
        name="interactions",
    )
    report = save_report(
        output,
        {name: values.mean(axis=1)[:, None] for name, values in evaluation.items()},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title="Fresh-RNG frozen cliff evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "training_truncations": {
                name: int(values.sum()) for name, values in truncations.items()
            },
            "evaluation_truncations": {
                name: int(values.sum()) for name, values in eval_truncated.items()
            },
            "bootstrap_mask": "Only true termination; all cutoff successors bootstrap before resetting",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
