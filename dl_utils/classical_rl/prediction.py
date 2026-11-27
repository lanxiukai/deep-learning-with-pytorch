"""Fixed-policy prediction with n-step TD, forward lambda-returns and online TD(lambda)."""

from itertools import count

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import discounted_returns, lambda_returns


def prediction_steps(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Yield transitions under the fixed policy, stopping on termination or the cap."""
    state = mdp.start_state
    steps = count() if max_steps is None else range(max_steps)
    for _ in steps:
        action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
        successor, reward, terminated = mdp.sample(state, action, transition_rng)
        yield state, reward, successor, terminated
        if terminated:
            break
        state = successor


def sample_prediction_fragment(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Return states (including the actual endpoint), rewards and true termination."""
    states, rewards = [mdp.start_state], []
    terminated = False
    for _, reward, successor, terminated in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        states.append(successor)
        rewards.append(reward)
    return states, rewards, terminated


def td_error(values, state, reward, successor, terminated, gamma):
    """Compute the one-step prediction error from the pre-update value table."""
    target = reward if terminated else reward + gamma * values[successor]
    return target - values[state]


def td_lambda_step(values, eligibility, transition, *, alpha, gamma, trace_decay):
    """Apply one online TD(lambda) update and return the pre-update TD error."""
    state, reward, successor, terminated = transition
    delta = td_error(values, state, reward, successor, terminated, gamma)
    eligibility *= gamma * trace_decay
    eligibility[state] += 1.0
    values += alpha * delta * eligibility
    return delta


def _update_values(values, visits, states, targets, alpha, *, start=0):
    for t, target in enumerate(targets, start=start):
        state = states[t]
        values[state] += alpha * (target - values[state])
        visits[state] += 1


def _train_prediction_fragment(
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
        at_end = terminated or length == max_steps
        for name, n in horizons.items():
            if length < n and not at_end:
                continue
            first = max(0, length - n)
            table = values[name]
            tail = 0.0 if terminated else table[successor]
            targets = discounted_returns(rewards[first:], gamma, tail_value=tail)
            # Only the oldest window is ready during sampling. At the boundary,
            # every remaining start uses the same pre-update endpoint value.
            if not at_end:
                targets = targets[:1]
            _update_values(table, visits[name], states, targets, alpha, start=first)

    table = values["lambda_return"]
    targets = lambda_returns(
        rewards, table[states], gamma, trace_decay, terminated=terminated
    )
    _update_values(table, visits["lambda_return"], states, targets, alpha)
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
            length, endpoint, terminated, observed_return = _train_prediction_fragment(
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
