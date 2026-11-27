"""Compare n-step TD, forward lambda-returns and online TD(lambda) on a random walk.

All methods observe the same fixed-policy trajectory. A full n-step window
updates as soon as its final reward arrives. At a cutoff, pending windows
bootstrap from the observed endpoint. Forward lambda-return targets use the
estimates frozen at the start of the fragment. Online TD(lambda) updates the
current value table after every transition with accumulating state traces.
"""

from itertools import product

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.prediction import (
    frozen_consistency,
    run_td_prediction,
    td_error,
    td_lambda_step,
)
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
TRACE_DECAY = 0.8  # Shared by the forward lambda-return and the online state trace.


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


def online_trace_steps(states, rewards, initial_values, *, alpha, gamma, trace_decay):
    """Show the trace and both online value tables after each step of a complete episode."""
    values = np.array(initial_values, dtype=float)
    td_0 = values.copy()
    eligibility = np.zeros_like(values)
    steps = []
    for t, reward in enumerate(rewards):
        state, successor = states[t : t + 2]
        terminated = t + 1 == len(rewards)
        transition = (state, reward, successor, terminated)
        td_0[state] += alpha * td_error(
            td_0, state, reward, successor, terminated, gamma
        )
        delta = td_lambda_step(
            values,
            eligibility,
            transition,
            alpha=alpha,
            gamma=gamma,
            trace_decay=trace_decay,
        )
        steps.append(
            {
                "td_error": delta,
                "eligibility": eligibility.copy(),
                "td_lambda_values": values.copy(),
                "td_0_values": td_0.copy(),
            }
        )
    return steps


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
            "eligibility_trace": "Accumulating state traces reset at each new fragment",
            "shared_fragments": True,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "boundary": "True termination uses zero. At a cutoff, bootstrap from the observed endpoint before resetting.",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": ALGORITHM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        project_root=PROJECT_ROOT,
    )
    states = (1, 2, 1, 3)
    rewards = (0.2, -0.1, 1.0)
    initial_values = (0.0, 0.3, -0.2, 0.4)
    write_json(
        output / "frozen_residual_identity.json",
        {
            str(terminated): frozen_consistency(
                states,
                rewards,
                initial_values,
                GAMMA,
                TRACE_DECAY,
                terminated=terminated,
            )
            for terminated in (True, False)
        },
    )
    write_json(
        output / "online_td_lambda_steps.json",
        {
            "states": states,
            "rewards": rewards,
            "initial_values": initial_values,
            "terminated": True,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "steps_by_lambda": {
                str(decay): online_trace_steps(
                    states,
                    rewards,
                    initial_values,
                    alpha=ALPHA,
                    gamma=GAMMA,
                    trace_decay=decay,
                )
                for decay in dict.fromkeys((0.0, TRACE_DECAY))
            },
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
