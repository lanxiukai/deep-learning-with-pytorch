"""Compare first-visit and every-visit MC prediction on a proper random walk.

Input: fixed uniform policy and complete terminating episodes; constants below.
Output: independent-run RMSE curves, episode budgets, values/counts and seeds.
Prerequisites: locked CPU NumPy/Matplotlib environment; no data or GPU.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.returns import discounted_returns, visit_indices
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/mc_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 5
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 3000


def main():
    for name, value in (("NUM_RUNS", NUM_RUNS), ("NUM_EPISODES", NUM_EPISODES)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(GAMMA) or not 0 <= GAMMA <= 1:
        raise ValueError("GAMMA must lie in [0, 1].")
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    methods = {"first_visit": True, "every_visit": False}
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "policy": policy,
            "paired_episode_data": True,
            "episode_limit": None,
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
            Path("dl_utils/classical_rl/returns.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    errors = {name: np.empty((NUM_RUNS, NUM_EPISODES)) for name in methods}
    lengths = np.empty((NUM_RUNS, NUM_EPISODES), dtype=int)
    returns = np.empty_like(lengths, dtype=float)
    terminal_states = np.empty_like(lengths)
    tables, seeds = {}, []
    for run in range(NUM_RUNS):
        action_rng, reward_rng, streams = make_rngs(SEED, run, ALGORITHM_ID)
        seeds.append({"run_index": run, "streams": streams})
        values = {name: np.zeros(mdp.num_states) for name in methods}
        counts = {name: np.zeros(mdp.num_states, dtype=int) for name in methods}
        for episode in range(NUM_EPISODES):
            state, terminated = mdp.start_state, False
            states, rewards = [], []
            # This proper finite walk terminates almost surely. No cap is
            # converted into an artificial zero-tail Monte Carlo episode.
            while not terminated:
                states.append(state)
                action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            targets = discounted_returns(rewards, GAMMA)
            for name, first_visit in methods.items():
                for time in visit_indices(states, first_visit=first_visit):
                    visited = states[time]
                    counts[name][visited] += 1
                    values[name][visited] += (
                        targets[time] - values[name][visited]
                    ) / counts[name][visited]
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[name][~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            lengths[run, episode] = len(rewards)
            returns[run, episode] = targets[0]
            terminal_states[run, episode] = state
        for name in methods:
            tables.setdefault(f"{name}_values", []).append(values[name].copy())
            tables.setdefault(f"{name}_counts", []).append(counts[name].copy())
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        truth=truth,
        policy=policy,
        **tables,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        discounted_returns=returns,
        terminal_states=terminal_states,
        terminated=np.ones_like(lengths, dtype=bool),
        truncated=np.zeros_like(lengths, dtype=bool),
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Nonterminal value RMSE",
        title="First-visit and every-visit MC: shared episodes",
        metadata={
            "unit": "Independent full learning run",
            "within_episode_visits_are_not_independent": True,
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": 0,
            "environment_steps_per_run": lengths.sum(axis=1),
            "selection": "Fixed budget; all runs retained",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
