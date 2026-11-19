"""Frozen finite-fragment Q targets, without collection or table-update loops.

Historical formula reference: reading-guide commit
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc, 7.2e-multistep.md sections 5–6
(retained extension). The a9023af curriculum keeps on-policy multistep methods
and traces as the shared foundation; these off-policy operators remain available
without becoming implementation tasks. Ordinary sampled-bootstrap IS and
expected-residual trace operators are different estimators.
"""

import numpy as np

from dl_utils.classical_rl.returns import discounted_target


def _fragment(q, policy, states, actions, rewards):
    q, policy = np.asarray(q, dtype=float), np.asarray(policy, dtype=float)
    states, actions, rewards = (
        np.asarray(states),
        np.asarray(actions),
        np.asarray(rewards, dtype=float),
    )
    return q, policy, states, actions, rewards


def expected_trace_targets(
    q,
    policy,
    states,
    actions,
    rewards,
    *,
    terminated,
    gamma,
    trace_decay,
    kind,
    behavior_probabilities=None,
):
    """Return frozen Expected-Sarsa/Retrace/TB labels, deltas and coefficients.

    c[i] gates propagation of delta[i] to EARLIER starts; the current error
    never receives rho[current]. No action at a terminal successor is queried.
    TB ignores behavior probabilities entirely. A cutoff retains E_pi Q(S_H).
    """
    q, policy, states, actions, rewards = _fragment(q, policy, states, actions, rewards)
    length = len(rewards)
    selected = policy[states[:length], actions[:length]]
    if kind == "retrace":
        behavior = np.asarray(behavior_probabilities, dtype=float)
        coefficients = trace_decay * np.minimum(1, selected / behavior[:length])
    elif kind == "tree_backup":
        coefficients = trace_decay * selected
    else:
        coefficients = np.zeros(length)
    delta = np.empty(length)
    for time in range(length):
        next_value = (
            0.0
            if terminated and time == length - 1
            else float(policy[states[time + 1]] @ q[states[time + 1]])
        )
        delta[time] = (
            rewards[time] + gamma * next_value - q[states[time], actions[time]]
        )
    correction = np.empty(length)
    correction[-1] = delta[-1]
    for time in range(length - 2, -1, -1):
        correction[time] = (
            delta[time] + gamma * coefficients[time + 1] * correction[time + 1]
        )
    targets = q[states[:length], actions[:length]] + correction
    return targets, delta, coefficients


def n_step_is_q_targets(
    q,
    policy,
    states,
    actions,
    rewards,
    behavior_probabilities,
    *,
    terminated,
    gamma,
    n_steps,
):
    """Sampled-bootstrap n-step labels plus the full conditioned-Q IS weights.

    Ratios start at t+1. When the window ends nonterminally, A[end] is sampled
    from behavior and INCLUDED in the product. True termination has no A_T.
    Even fragments shorter than n produce one target for every executed start.
    """
    q, policy, states, actions, rewards = _fragment(q, policy, states, actions, rewards)
    length = len(rewards)
    behavior = np.asarray(behavior_probabilities, dtype=float)
    targets, weights, spans = (
        np.empty(length),
        np.empty(length),
        np.empty(length, dtype=int),
    )
    for time in range(length):
        end = min(time + n_steps, length)
        terminal_end = terminated and end == length
        bootstrap = 0.0 if terminal_end else float(q[states[end], actions[end]])
        targets[time] = discounted_target(
            rewards[time:end], gamma, bootstrap_value=bootstrap
        )
        last_ratio = end - 1 if terminal_end else end
        weight = 1.0
        for index in range(time + 1, last_ratio + 1):
            weight *= policy[states[index], actions[index]] / behavior[index]
        weights[time], spans[time] = weight, end - time
    return targets, weights, spans
