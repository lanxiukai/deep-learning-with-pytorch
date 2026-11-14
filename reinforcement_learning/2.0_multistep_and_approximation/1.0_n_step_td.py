"""Compare online n-step TD, including short terminal and cutoff tails.

Input: fixed uniform random-walk policy and n values below; no model in updates.
Output: independent-run RMSE, actual transitions/update counts and final tables.
Prerequisites: locked CPU environment. At cutoff, bootstrap the real last state;
after any boundary flush all pending starts without further environment calls.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.returns import discounted_target
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/n_step_td"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 120
NUM_NONTERMINAL = 9
N_STEPS = (1, 4, 8)
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID_BASE = 5000


def main():
    for name, value in (
        ("NUM_RUNS", NUM_RUNS),
        ("NUM_EPISODES", NUM_EPISODES),
        ("MAX_EPISODE_STEPS", MAX_EPISODE_STEPS),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(GAMMA) or not 0 <= GAMMA <= 1:
        raise ValueError("GAMMA must lie in [0, 1].")
    if not np.isfinite(ALPHA) or not 0 < ALPHA <= 1:
        raise ValueError("ALPHA must lie in (0, 1].")
    if (
        not N_STEPS
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in N_STEPS)
        or len(set(N_STEPS)) != len(N_STEPS)
    ):
        raise ValueError("N_STEPS must contain distinct positive integers.")
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "n_steps": N_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "boundary": "Terminal zero; cutoff value frozen before final full-window update and tail flushing",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": f"{ALGORITHM_ID_BASE} + n",
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/returns.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    errors, logs, tables, seeds = {}, {}, {}, []
    for n in N_STEPS:
        label = f"n_{n}"
        errors[label] = np.empty((NUM_RUNS, NUM_EPISODES))
        lengths = np.empty_like(errors[label], dtype=int)
        updates = np.empty_like(lengths)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        for run in range(NUM_RUNS):
            action_rng, reward_rng, streams = make_rngs(
                SEED, run, ALGORITHM_ID_BASE + n
            )
            seeds.append({"n": n, "run_index": run, "streams": streams})
            values = np.zeros(mdp.num_states)
            counts = np.zeros(mdp.num_states, dtype=int)
            for episode in range(NUM_EPISODES):
                state, terminated, update_count = mdp.start_state, False, 0
                states, rewards = [state], []
                length = 0
                for time in range(MAX_EPISODE_STEPS):
                    action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    states.append(next_state)
                    rewards.append(reward)
                    length = len(rewards)
                    boundary = 0.0 if terminated else float(values[next_state])
                    if length >= n:
                        tau = length - n
                        target = discounted_target(
                            rewards[tau:length], GAMMA, bootstrap_value=boundary
                        )
                        values[states[tau]] += ALPHA * (target - values[states[tau]])
                        counts[states[tau]] += 1
                        update_count += 1
                    if terminated or length == MAX_EPISODE_STEPS:
                        # This also runs when length < n: no start is dropped.
                        for tau in range(max(0, length - n + 1), length):
                            target = discounted_target(
                                rewards[tau:length], GAMMA, bootstrap_value=boundary
                            )
                            values[states[tau]] += ALPHA * (
                                target - values[states[tau]]
                            )
                            counts[states[tau]] += 1
                            update_count += 1
                        break
                    state = next_state
                errors[label][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
                lengths[run, episode] = length
                updates[run, episode] = update_count
                truncated[run, episode] = not terminated
                last_states[run, episode] = states[-1]
            tables.setdefault(f"{label}_values", []).append(values.copy())
            tables.setdefault(f"{label}_counts", []).append(counts.copy())
        for key, value in (
            ("lengths", lengths),
            ("updates", updates),
            ("truncated", truncated),
            ("last_states", last_states),
        ):
            logs[f"{label}_{key}"] = value
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        truth=truth,
        policy=policy,
        **tables,
    )
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="Online n-step TD: terminal and bootstrapped cutoff tails",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "truncations": {
                name: int(logs[f"{name}_truncated"].sum()) for name in errors
            },
            "updates_equal_transitions": all(
                np.array_equal(logs[f"{name}_lengths"], logs[f"{name}_updates"])
                for name in errors
            ),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
