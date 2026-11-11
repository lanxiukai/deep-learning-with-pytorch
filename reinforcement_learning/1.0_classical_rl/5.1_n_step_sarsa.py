"""Online n-step Sarsa with actual successor actions and complete tail flushing.

Input: the small cliff task, fixed epsilon-soft behavior and n values below.
Output: training rewards, full budgets/end flags, Q tables and independent
frozen evaluation. Cutoff boundary Q is frozen before the final full-window
update and pending-tail flush. Prerequisite: locked CPU environment.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.reporting import create_run, save_report, write_json
from dl_utils.classical_rl.returns import discounted_target
from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/n_step_sarsa"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 6
N_STEPS = (1, 4, 8)
ALPHA = 0.1
GAMMA = 1.0
EPSILON = 0.1
SEED = 42
ALGORITHM_ID_BASE = 5100
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200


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
    if (
        not N_STEPS
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in N_STEPS)
        or len(set(N_STEPS)) != len(N_STEPS)
    ):
        raise ValueError("N_STEPS must contain distinct positive integers.")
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
            "n_steps": N_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "budget": "Equal episode caps; actual transition counts retained separately",
            "cutoff_boundary": "Q(S_L,A_L) sampled and frozen before final full-window update and tail flush",
            "seed_recipe": {
                "entropy": SEED,
                "training_algorithm_id": f"{ALGORITHM_ID_BASE} + n",
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            *[
                Path(f"dl_utils/classical_rl/{name}.py")
                for name in (
                    "tabular",
                    "policies",
                    "returns",
                    "randomness",
                    "reporting",
                )
            ],
        ],
        project_root=PROJECT_ROOT,
    )
    returns, interactions, evaluation, logs, tables, seeds = {}, {}, {}, {}, {}, []
    for n in N_STEPS:
        label = f"n_{n}"
        returns[label] = np.empty((NUM_RUNS, NUM_EPISODES))
        lengths = np.empty_like(returns[label], dtype=int)
        updates = np.empty_like(lengths)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        eval_scores = np.empty((NUM_RUNS, EVALUATION_EPISODES))
        eval_truncated = np.empty_like(eval_scores, dtype=bool)
        for run in range(NUM_RUNS):
            action_rng, reward_rng, streams = make_rngs(
                SEED, run, ALGORITHM_ID_BASE + n
            )
            seeds.append(
                {"n": n, "run_index": run, "phase": "training", "streams": streams}
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            counts = np.zeros_like(q, dtype=int)
            for episode in range(NUM_EPISODES):
                state, score, terminated, update_count = mdp.start_state, 0.0, False, 0
                action = int(
                    action_rng.choice(
                        mdp.num_actions,
                        p=epsilon_greedy_probabilities(q[state], EPSILON),
                    )
                )
                states, actions, rewards = [state], [action], []
                length = 0
                for time in range(MAX_EPISODE_STEPS):
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    score += reward
                    # Sample A[t+1] before any pending Q update, then carry it.
                    next_action = (
                        0
                        if terminated
                        else int(
                            action_rng.choice(
                                mdp.num_actions,
                                p=epsilon_greedy_probabilities(q[next_state], EPSILON),
                            )
                        )
                    )
                    states.append(next_state)
                    rewards.append(reward)
                    if not terminated:
                        actions.append(next_action)
                    length = len(rewards)
                    boundary = 0.0 if terminated else float(q[next_state, next_action])
                    if length >= n:
                        tau = length - n
                        target = discounted_target(
                            rewards[tau:length], GAMMA, bootstrap_value=boundary
                        )
                        pair = states[tau], actions[tau]
                        q[pair] += ALPHA * (target - q[pair])
                        counts[pair] += 1
                        update_count += 1
                    if terminated or length == MAX_EPISODE_STEPS:
                        for tau in range(max(0, length - n + 1), length):
                            target = discounted_target(
                                rewards[tau:length], GAMMA, bootstrap_value=boundary
                            )
                            pair = states[tau], actions[tau]
                            q[pair] += ALPHA * (target - q[pair])
                            counts[pair] += 1
                            update_count += 1
                        break
                    state, action = next_state, next_action
                returns[label][run, episode] = score
                lengths[run, episode] = length
                updates[run, episode] = update_count
                truncated[run, episode] = not terminated
                last_states[run, episode] = states[-1]
            frozen = epsilon_greedy_probabilities(q, 0.0)
            for key, value in (("q", q), ("counts", counts), ("greedy_policy", frozen)):
                tables.setdefault(f"{label}_{key}", []).append(value.copy())
            eval_actions, eval_rewards, streams = make_rngs(
                SEED, run, ALGORITHM_ID_BASE + n + 10000
            )
            seeds.append(
                {
                    "n": n,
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
                eval_scores[run, episode] = score
                eval_truncated[run, episode] = not terminated
        interactions[label] = lengths.cumsum(axis=1)
        evaluation[label] = eval_scores.mean(axis=1)[:, None]
        for key, value in (
            ("lengths", lengths),
            ("updates", updates),
            ("truncated", truncated),
            ("last_states", last_states),
            ("evaluation_returns", eval_scores),
            ("evaluation_truncated", eval_truncated),
        ):
            logs[f"{label}_{key}"] = value
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    steps = np.arange(1, NUM_EPISODES + 1)
    save_report(
        output,
        returns,
        steps=steps,
        xlabel="Training episodes or capped fragments",
        ylabel="Undiscounted observed reward (prefix at cutoff)",
        title="Online n-step Sarsa",
        name="training",
    )
    save_report(
        output,
        interactions,
        steps=steps,
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title="n-step Sarsa interaction budgets",
        name="interactions",
    )
    report = save_report(
        output,
        evaluation,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title="Fresh-RNG n-step Sarsa evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "training_truncations": {
                name: int(logs[f"{name}_truncated"].sum()) for name in returns
            },
            "evaluation_truncations": {
                name: int(logs[f"{name}_evaluation_truncated"].sum())
                for name in returns
            },
            "updates_equal_transitions": all(
                np.array_equal(logs[f"{name}_lengths"], logs[f"{name}_updates"])
                for name in returns
            ),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
