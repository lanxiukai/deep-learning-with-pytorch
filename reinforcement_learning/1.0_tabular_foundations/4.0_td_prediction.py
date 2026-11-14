"""Online tabular TD(0) prediction against an exactly solved random walk.

Input: fixed uniform policy, alpha/gamma and episode/step budgets below.
Output: independent-run value errors, final tables, actual steps and end flags.
Prerequisites: locked CPU NumPy/Matplotlib environment. Cutoffs bootstrap.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/td_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
NUM_NONTERMINAL = 5
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 4000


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
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "cutoff_semantics": "Bootstrap true successor, then reset for a new sample episode",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": ALGORITHM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    errors = np.empty((NUM_RUNS, NUM_EPISODES))
    lengths = np.empty_like(errors, dtype=int)
    truncated = np.empty_like(errors, dtype=bool)
    last_states = np.empty_like(lengths)
    observed_returns = np.empty_like(errors)
    final_values, final_visits, seeds = [], [], []
    for run in range(NUM_RUNS):
        action_rng, reward_rng, streams = make_rngs(SEED, run, ALGORITHM_ID)
        seeds.append({"run_index": run, "streams": streams})
        values = np.zeros(mdp.num_states)
        visits = np.zeros(mdp.num_states, dtype=int)
        for episode in range(NUM_EPISODES):
            state, score, terminated = mdp.start_state, 0.0, False
            episode_length = 0
            for time in range(MAX_EPISODE_STEPS):
                episode_length += 1
                action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                next_state, reward, terminated = mdp.sample(state, action, reward_rng)
                # Compute both terms from the old table, including self-loops.
                target = reward + GAMMA * (0.0 if terminated else values[next_state])
                delta = target - values[state]
                values[state] += ALPHA * delta
                visits[state] += 1
                score += GAMMA**time * reward
                state = next_state
                if terminated:
                    break
            errors[run, episode] = np.sqrt(
                np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
            )
            lengths[run, episode] = episode_length
            observed_returns[run, episode] = score
            truncated[run, episode] = not terminated
            last_states[run, episode] = state
        final_values.append(values.copy())
        final_visits.append(visits.copy())
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        values=final_values,
        visits=final_visits,
        truth=truth,
        policy=policy,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        truncated=truncated,
        last_states=last_states,
        observed_discounted_returns=observed_returns,
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        {"td_0": errors},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="TD(0) prediction versus the exact policy value",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": int(truncated.sum()),
            "all_runs_retained": True,
            "environment_steps_per_run": lengths.sum(axis=1),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
