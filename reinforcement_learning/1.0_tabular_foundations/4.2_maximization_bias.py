"""Expose maximization bias with noisy successor actions, then compare Double Q.

Input: A chooses left to B (reward 0) or right to terminal (reward 0); B has
ten terminal actions with Normal(-0.1, 1) rewards. Every episode takes 1–2 steps.
Output: left-choice/bias curves, full run data, tables and frozen evaluation.
Prerequisites: locked CPU NumPy/Matplotlib environment; no external data.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities, random_argmax
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/maximization_bias"
NUM_RUNS = 100
NUM_EPISODES = 300
NUM_NOISY_ACTIONS = 10
NOISY_MEAN = -0.1
NOISY_STD = 1.0
ALPHA = 0.1
EPSILON = 0.1
SEED = 42
EVALUATION_EPISODES = 200
METHOD_IDS = {"q_learning": 4200, "double_q": 4201}


def main():
    for name, value in (
        ("NUM_RUNS", NUM_RUNS),
        ("NUM_EPISODES", NUM_EPISODES),
        ("EVALUATION_EPISODES", EVALUATION_EPISODES),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(ALPHA) or not 0 < ALPHA <= 1:
        raise ValueError("ALPHA must lie in (0, 1].")
    if not np.isfinite(EPSILON) or not 0 <= EPSILON <= 1:
        raise ValueError("EPSILON must lie in [0, 1].")
    if (
        isinstance(NUM_NOISY_ACTIONS, bool)
        or not isinstance(NUM_NOISY_ACTIONS, int)
        or NUM_NOISY_ACTIONS < 2
    ):
        raise ValueError("NUM_NOISY_ACTIONS must be an integer of at least two.")
    if not np.isfinite(NOISY_MEAN) or not np.isfinite(NOISY_STD) or NOISY_STD <= 0:
        raise ValueError("Noise mean must be finite and standard deviation positive.")
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "A: left to B or right to terminal; B: noisy terminal actions",
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "num_noisy_actions": NUM_NOISY_ACTIONS,
            "noise_mean": NOISY_MEAN,
            "noise_std": NOISY_STD,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "gamma": 1.0,
            "evaluation_episodes": EVALUATION_EPISODES,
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
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    choices = {name: np.empty((NUM_RUNS, NUM_EPISODES)) for name in METHOD_IDS}
    estimates = {name: np.empty((NUM_RUNS, NUM_EPISODES)) for name in METHOD_IDS}
    train_rewards = {name: np.empty((NUM_RUNS, NUM_EPISODES)) for name in METHOD_IDS}
    evaluation = {
        name: np.empty((NUM_RUNS, EVALUATION_EPISODES)) for name in METHOD_IDS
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
            q_a = np.zeros((2, NUM_NOISY_ACTIONS))
            q_b = np.zeros_like(q_a)
            for episode in range(NUM_EPISODES):
                state, terminated, score = 0, False, 0.0
                while not terminated:
                    num_actions = 2 if state == 0 else NUM_NOISY_ACTIONS
                    values = (
                        q_a[state, :num_actions] + q_b[state, :num_actions]
                        if method == "double_q"
                        else q_a[state, :num_actions]
                    )
                    action = int(
                        action_rng.choice(
                            num_actions, p=epsilon_greedy_probabilities(values, EPSILON)
                        )
                    )
                    if state == 0:
                        choices[method][run, episode] = action == 0
                        next_state, reward, terminated = (
                            (1, 0.0, False) if action == 0 else (2, 0.0, True)
                        )
                    else:
                        next_state, reward, terminated = (
                            2,
                            float(reward_rng.normal(NOISY_MEAN, NOISY_STD)),
                            True,
                        )
                    if method == "q_learning":
                        target = reward + (0.0 if terminated else q_a[next_state].max())
                        q_a[state, action] += ALPHA * (target - q_a[state, action])
                    else:
                        update, other = (
                            (q_a, q_b) if action_rng.random() < 0.5 else (q_b, q_a)
                        )
                        selected = (
                            0
                            if terminated
                            else random_argmax(update[next_state], action_rng)
                        )
                        target = reward + (
                            0.0 if terminated else other[next_state, selected]
                        )
                        update[state, action] += ALPHA * (
                            target - update[state, action]
                        )
                    score += reward
                    state = next_state
                train_rewards[method][run, episode] = score
                estimates[method][run, episode] = (
                    (q_a[0, 0] + q_b[0, 0]) / 2 if method == "double_q" else q_a[0, 0]
                )
            frozen_values = (q_a + q_b) / 2 if method == "double_q" else q_a
            frozen_a = epsilon_greedy_probabilities(frozen_values[0, :2], 0.0)
            tables.setdefault(f"{method}_q_a", []).append(q_a.copy())
            tables.setdefault(f"{method}_q_b", []).append(q_b.copy())
            tables.setdefault(f"{method}_exact_frozen_value", []).append(
                float(frozen_a[0] * NOISY_MEAN)
            )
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
                action = int(eval_actions.choice(2, p=frozen_a))
                if action == 0:
                    # B's greedy action has the same reward law for every arm.
                    eval_actions.choice(
                        NUM_NOISY_ACTIONS,
                        p=epsilon_greedy_probabilities(frozen_values[1], 0.0),
                    )
                    evaluation[method][run, episode] = eval_rewards.normal(
                        NOISY_MEAN, NOISY_STD
                    )
                else:
                    evaluation[method][run, episode] = 0.0
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        **{
            f"{name}_{metric}": values[name]
            for name in METHOD_IDS
            for metric, values in (
                ("left_action", choices),
                ("training_reward", train_rewards),
                ("evaluation_reward", evaluation),
            )
        },
    )
    write_json(output / "seeds.json", seeds)
    steps = np.arange(1, NUM_EPISODES + 1)
    save_report(
        output,
        {name: value.cumsum(axis=1) / steps for name, value in choices.items()},
        steps=steps,
        xlabel="Complete training episodes",
        ylabel="Cumulative fraction choosing left at A",
        title="Noisy maximization: left is truly worse",
        name="choices",
    )
    report = save_report(
        output,
        {name: value - NOISY_MEAN for name, value in estimates.items()},
        steps=steps,
        xlabel="Complete training episodes",
        ylabel="Estimated Q(A,left) minus its true -0.1",
        title="Selection and evaluation noise: Q-learning versus Double Q",
        name="bias",
    )
    save_report(
        output,
        {name: value.mean(axis=1)[:, None] for name, value in evaluation.items()},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen-policy mean reward",
        title="Noisy-choice frozen evaluation with fresh RNG",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": 0,
            "all_runs_retained": True,
            "environment_steps_per_run": {
                name: NUM_EPISODES + values.sum(axis=1)
                for name, values in choices.items()
            },
            "interpretation": "One noisy teaching MDP, not a general algorithm ranking",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
