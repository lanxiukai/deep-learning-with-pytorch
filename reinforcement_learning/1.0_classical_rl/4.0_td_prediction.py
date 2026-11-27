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
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.rl_math import discounted_returns, discounted_target
from dl_utils.classical_rl.sampling import prediction_steps
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.classical_rl.temporal_difference import (
    lambda_returns,
    td_error,
    td_lambda_step,
    update_forward_lambda,
    update_n_step_td,
)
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


def train_prediction_fragment(
    mdp,
    policy,
    action_rng,
    transition_rng,
    horizons,
    values,
    visits,
    *,
    alpha,
    gamma,
    trace_decay,
    max_steps,
):
    """Update online learners as rewards arrive, then fit the frozen forward targets."""
    states, rewards = [mdp.start_state], []
    observed_return, terminated = 0.0, False
    online_values = values["td_lambda"]
    # Values persist across fragments. Each environment reset starts a fresh trace.
    eligibility = np.zeros_like(online_values)
    for transition in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        state, reward, successor, terminated = transition
        td_lambda_step(
            online_values,
            eligibility,
            transition,
            alpha=alpha,
            gamma=gamma,
            trace_decay=trace_decay,
        )
        visits["td_lambda"][state] += 1  # One visit can change several state values.
        states.append(successor)
        rewards.append(reward)
        length = len(rewards)
        observed_return += gamma ** (length - 1) * reward
        truncated = not terminated and length == max_steps
        for name, n in horizons.items():
            update_n_step_td(
                values[name],
                visits[name],
                states,
                rewards,
                n=n,
                alpha=alpha,
                gamma=gamma,
                terminated=terminated,
                truncated=truncated,
            )

    update_forward_lambda(
        values["lambda_return"],
        visits["lambda_return"],
        states,
        rewards,
        alpha=alpha,
        gamma=gamma,
        trace_decay=trace_decay,
        terminated=terminated,
    )
    return len(rewards), states[-1], terminated, observed_return


def run_td_prediction(
    mdp,
    policy,
    truth,
    *,
    base_seed,
    algorithm_id,
    alpha,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    n_steps,
    trace_decay,
    on_run_complete=None,
):
    """Estimate the same policy from one shared stream of transitions per run."""
    horizons = {}
    for n in n_steps:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("TD horizons must be positive integers.")
        horizons["td_0" if n == 1 else f"n_{n}"] = n
    methods = [*horizons, "lambda_return", "td_lambda"]
    value_shape = (num_runs, mdp.num_states)
    log_shape = (num_runs, num_episodes)
    values = {name: np.zeros(value_shape) for name in methods}
    visits = {name: np.zeros(value_shape, dtype=int) for name in methods}
    errors = {name: np.empty(log_shape) for name in methods}
    logs = {
        "lengths": np.empty(log_shape, dtype=int),
        "truncated": np.empty(log_shape, dtype=bool),
        "last_states": np.empty(log_shape, dtype=int),
        "observed_discounted_returns": np.empty(log_shape),
    }
    nonterminal = ~mdp.terminal
    seeds = []
    for run in range(num_runs):
        action_rng, transition_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "streams": streams})
        run_values = {name: values[name][run] for name in methods}
        run_visits = {name: visits[name][run] for name in methods}
        for episode in range(num_episodes):
            length, endpoint, terminated, observed_return = train_prediction_fragment(
                mdp,
                policy,
                action_rng,
                transition_rng,
                horizons,
                run_values,
                run_visits,
                alpha=alpha,
                gamma=gamma,
                trace_decay=trace_decay,
                max_steps=max_episode_steps,
            )
            logs["lengths"][run, episode] = length
            logs["truncated"][run, episode] = not terminated
            logs["last_states"][run, episode] = endpoint
            logs["observed_discounted_returns"][run, episode] = observed_return
            for name, table in run_values.items():
                errors[name][run, episode] = np.sqrt(
                    np.mean((table[nonterminal] - truth[nonterminal]) ** 2)
                )
        if on_run_complete is not None:
            on_run_complete(1)
    return errors, values, visits, logs, seeds


def frozen_consistency(
    states, rewards, frozen_values, gamma, trace_decay, *, terminated
):
    """Compare frozen forward returns with discounted TD residual sums."""
    states = np.asarray(states, dtype=int)
    frozen_values = np.asarray(frozen_values, dtype=float)
    targets = lambda_returns(
        rewards, frozen_values[states], gamma, trace_decay, terminated=terminated
    )
    deltas = np.empty(len(rewards))
    for t, reward in enumerate(rewards):
        deltas[t] = td_error(
            frozen_values,
            states[t],
            reward,
            states[t + 1],
            terminated and t == len(rewards) - 1,
            gamma,
        )
    value_differences = targets - frozen_values[states[:-1]]
    residual_sums = discounted_returns(deltas, gamma * trace_decay)
    return {
        "targets": targets,
        "lambda_return_minus_value": value_differences,
        "weighted_td_residual_sums": residual_sums,
        "maximum_per_visit_error": float(
            np.max(np.abs(value_differences - residual_sums), initial=0.0)
        ),
    }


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
