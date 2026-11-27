"""Compare TD(0), longer n-step TD and forward lambda-returns on a random walk.

All methods observe the same fixed-policy trajectory. A full n-step window
updates as soon as its final reward arrives. At a cutoff, pending windows
bootstrap from the observed endpoint. Lambda targets use the estimates frozen
at the start of the fragment.
"""

from itertools import product

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.prediction import frozen_consistency, run_td_prediction
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.classical_rl.tabular_updates import discounted_target
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/td_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 120
NUM_NONTERMINAL = 9
N_STEPS = (1, 4, 8)  # n=1 is TD(0).
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 5000
TRACE_DECAY = 0.8


def two_step_importance_check(gamma):
    """Enumerate a two-step task paying the chosen action at each step."""
    behavior, target = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    weighted_mean = target_mean = behavior_mean = 0.0
    for actions in product(range(2), repeat=2):
        indices = list(actions)
        probability = behavior[indices].prod()
        weight = (target[indices] / behavior[indices]).prod()
        g = discounted_target(actions, gamma)
        behavior_mean += probability * g
        weighted_mean += probability * weight * g
        target_mean += target[indices].prod() * g
    return {
        "behavior_mean": behavior_mean,
        "weighted_mean": weighted_mean,
        "target_mean": target_mean,
    }


def main():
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
            "lambda": TRACE_DECAY,
            "shared_fragments": True,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "boundary": "True termination uses zero. At a cutoff, pending updates share the frozen endpoint estimate.",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": ALGORITHM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        project_root=PROJECT_ROOT,
    )
    write_json(
        output / "frozen_residual_identity.json",
        {
            str(terminated): frozen_consistency(
                [1, 2, 1, 3],
                [0.2, -0.1, 1.0],
                [0.0, 0.3, -0.2, 0.4],
                GAMMA,
                TRACE_DECAY,
                terminated=terminated,
            )
            for terminated in (True, False)
        },
    )
    write_json(output / "two_step_importance.json", two_step_importance_check(GAMMA))
    with tqdm(total=NUM_RUNS, desc="TD prediction", unit="run") as progress:
        errors, values, visits, logs, seeds = run_td_prediction(
            mdp,
            policy,
            truth,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            trace_decay=TRACE_DECAY,
            alpha=ALPHA,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            n_steps=N_STEPS,
            on_run_complete=progress.update,
        )
    tables = {"truth": truth, "policy": policy}
    for name in errors:
        # The one-step estimates keep their original archive keys.
        if name == "td_0":
            tables["values"], tables["visits"] = values[name], visits[name]
        else:
            tables[f"{name}_values"], tables[f"{name}_counts"] = (
                values[name],
                visits[name],
            )
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="TD prediction on shared random walks",
    )
    steps_per_run = logs["lengths"].sum(axis=1)
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "truncations": int(logs["truncated"].sum()),
            "environment_steps_per_run": steps_per_run,
            "updates_equal_transitions": all(
                np.array_equal(counts.sum(axis=1), steps_per_run)
                for counts in visits.values()
            ),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
