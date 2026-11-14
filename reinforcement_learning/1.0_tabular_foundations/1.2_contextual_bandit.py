"""Compare context-aware and context-ignoring epsilon-greedy learners.

The two-context reward table and uniform context distribution are explicit.
Save online learning trajectories against a contextual oracle, exact seeds,
run dispersion and source evidence. CPU NumPy; no downloads or prerequisites
beyond the repository's locked environment.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.bandits import EpsilonGreedy
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/contextual_bandit"
PROBABILITIES = ((0.9, 0.2), (0.1, 0.8))
NUM_RUNS = 30
NUM_STEPS = 5000
EPSILON = 0.1
SEED = 42


def main():
    probabilities = np.asarray(PROBABILITIES)
    if (
        probabilities.shape != (2, 2)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or NUM_RUNS < 2
        or NUM_STEPS < 1
    ):
        raise ValueError(
            "Require a valid two-context/two-action Bernoulli task and positive run budget."
        )
    output = create_run(
        OUTPUT_DIR,
        {
            "probabilities": probabilities,
            "num_runs": NUM_RUNS,
            "num_steps": NUM_STEPS,
            "epsilon": EPSILON,
            "seed": SEED,
            "context_distribution": [0.5, 0.5],
            "contextual_oracle_mean": float(probabilities.max(axis=1).mean()),
            "best_context_ignoring_mean": float(probabilities.mean(axis=0).max()),
            "seed_recipe": "Context PCG64 SeedSequence(seed,spawn_key=(run,12,2)); action/reward make_rngs IDs120/121",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/bandits.py"),
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    contexts = np.empty((NUM_RUNS, NUM_STEPS), dtype=np.int64)
    seeds, states, raw = [], [], {}
    for run in range(NUM_RUNS):
        sequence = np.random.SeedSequence(SEED, spawn_key=(run, 12, 2))
        contexts[run] = np.random.Generator(np.random.PCG64(sequence)).integers(
            2, size=NUM_STEPS
        )
        seeds.append(
            {
                "run": run,
                "purpose": "contexts matched between methods",
                "seed_sequence": sequence.state,
                "bit_generator": "PCG64",
            }
        )
    regrets, cumulative_rewards, optimal_shares = {}, {}, {}
    for method_id, method in enumerate(("Context-aware", "Context-ignoring")):
        actions = np.empty_like(contexts)
        rewards = np.empty_like(contexts)
        for run in range(NUM_RUNS):
            action_rng, reward_rng, streams = make_rngs(SEED, run, 120 + method_id)
            learners = [
                EpsilonGreedy(2, EPSILON) for _ in range(2 if method_id == 0 else 1)
            ]
            for step in range(NUM_STEPS):
                context = int(contexts[run, step])
                learner = learners[context if method_id == 0 else 0]
                action = learner.select_action(action_rng)
                reward = int(reward_rng.random() < probabilities[context, action])
                learner.update(action, reward)
                actions[run, step], rewards[run, step] = action, reward
            seeds.append({"run": run, "method": method, "streams": streams})
            states.append(
                {
                    "run": run,
                    "method": method,
                    "states": [learner.state() for learner in learners],
                }
            )
        chosen = probabilities[contexts, actions]
        oracle = probabilities.max(axis=1)[contexts]
        regrets[method] = (oracle - chosen).cumsum(axis=1)
        cumulative_rewards[method] = rewards.cumsum(axis=1)
        optimal_shares[method] = (chosen == oracle).cumsum(axis=1) / np.arange(
            1, NUM_STEPS + 1
        )
        raw[f"method_{method_id}_actions"], raw[f"method_{method_id}_rewards"] = (
            actions,
            rewards,
        )
    for metric, curves, ylabel in (
        ("regret", regrets, "Cumulative contextual-oracle pseudo-regret"),
        ("reward", cumulative_rewards, "Cumulative realized reward"),
        (
            "optimal_share",
            optimal_shares,
            "Cumulative contextual optimal-action proportion",
        ),
    ):
        save_report(
            output,
            curves,
            steps=np.arange(1, NUM_STEPS + 1),
            xlabel="Learning pulls",
            ylabel=ylabel,
            title="Context information in a two-context Bernoulli task",
            name=metric,
            metadata={
                "evaluation": "Full online learning runs, not frozen policies",
                "contexts": "Matched within each run; independent between runs",
                "oracle_mean": float(probabilities.max(axis=1).mean()),
                "context_ignoring_best_mean": float(probabilities.mean(axis=0).max()),
            },
        )
    np.savez_compressed(
        output / "trajectories.npz",
        contexts=contexts,
        probabilities=probabilities,
        **raw,
    )
    write_json(output / "seeds.json", seeds)
    write_json(output / "final_states.json", states)
    print(output)
    return output


if __name__ == "__main__":
    main()
