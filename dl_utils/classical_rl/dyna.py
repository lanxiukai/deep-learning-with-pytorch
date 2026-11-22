"""Dyna model learning and tabular planning runs."""

import numpy as np

from dl_utils.classical_rl.dyna_model import DeterministicModel, PriorityQueue
from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import (
    epsilon_greedy_probabilities,
    q_learning_error,
)


def run_dyna_q(
    mdp,
    planning_steps,
    run_index,
    *,
    base_seed,
    real_steps,
    record_every,
    alpha,
    epsilon,
    gamma,
):
    """Compare real and model-generated Q-learning updates for one run."""
    scores = np.zeros(real_steps // record_every)
    algorithm_id = 600 + planning_steps
    action_rng, environment_rng, stream = make_rngs(base_seed, run_index, algorithm_id)
    planning_sequence = np.random.SeedSequence(
        base_seed, spawn_key=(run_index, algorithm_id, 2)
    )
    planning_rng = np.random.default_rng(planning_sequence)
    seed_record = {
        "planning_steps": planning_steps,
        "run": run_index,
        **stream,
        "planning": planning_sequence.state,
    }
    q = np.zeros((mdp.num_states, mdp.num_actions))
    model = DeterministicModel(mdp.num_states, mdp.num_actions)
    states, actions = (
        np.zeros(real_steps, dtype=int),
        np.zeros(real_steps, dtype=int),
    )
    rewards, terminated = np.zeros(real_steps), np.zeros(real_steps, dtype=bool)
    state, goals, model_updates = mdp.start_state, 0, 0
    for index in range(real_steps):
        action = int(
            action_rng.choice(
                mdp.num_actions,
                p=epsilon_greedy_probabilities(q[state], epsilon),
            )
        )
        pair = (state, action)
        transition = mdp.sample(state, action, environment_rng)
        q[pair] += alpha * q_learning_error(q, pair, transition, gamma)
        model.observe(*pair, *transition, real_step=index + 1)
        for _ in range(planning_steps):
            simulated_pair = model.sample_pair(planning_rng)
            simulated = model.transition(*simulated_pair)
            q[simulated_pair] += alpha * q_learning_error(
                q, simulated_pair, simulated, gamma
            )
            model_updates += 1
        next_state, reward, done = transition
        states[index], actions[index] = state, action
        rewards[index], terminated[index] = reward, done
        goals += int(done)
        if (index + 1) % record_every == 0:
            scores[(index + 1) // record_every - 1] = goals
        state = mdp.start_state if done else next_state
    policy = epsilon_greedy_probabilities(q, 0)
    value = exact_policy_value(mdp, policy, gamma)[mdp.start_state]
    metric = {
        "planning_steps": planning_steps,
        "run": run_index,
        "real_samples": real_steps,
        "real_value_updates": real_steps,
        "model_backups": model_updates,
        "goals": goals,
        "frozen_greedy_start_value": value,
    }
    arrays = {
        "q": q,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "terminated": terminated,
    }
    return scores, seed_record, metric, arrays, model


def run_dyna_q_plus(
    original,
    changed,
    layout,
    layout_index,
    plus,
    label,
    run_index,
    *,
    base_seed,
    real_steps,
    record_every,
    change_step,
    planning_steps,
    alpha,
    epsilon,
    gamma,
    kappa,
):
    """Adapt a Dyna learner to one declared change in the maze."""
    scores = np.zeros(real_steps // record_every)
    windows = np.zeros(real_steps // record_every)
    algorithm_id = 610 + 2 * layout_index + int(plus)
    action_rng, environment_rng, stream = make_rngs(base_seed, run_index, algorithm_id)
    sequence = np.random.SeedSequence(base_seed, spawn_key=(run_index, algorithm_id, 2))
    planning_rng = np.random.default_rng(sequence)
    seed_record = {
        "layout": layout,
        "plus": plus,
        "run": run_index,
        **stream,
        "planning": sequence.state,
    }
    q = np.zeros((original.num_states, original.num_actions))
    model = DeterministicModel(original.num_states, original.num_actions)
    rewards, actions = np.zeros(real_steps), np.zeros(real_steps, dtype=int)
    states, terminated = (
        np.zeros(real_steps, dtype=int),
        np.zeros(real_steps, dtype=bool),
    )
    state, goals, model_backups, bonus_sum = original.start_state, 0, 0, 0.0
    first_changed_goal = None
    # The changed deterministic maze is an evaluator for stale backups.
    new_successors = changed.P.argmax(axis=-1)
    stale_backups, stale_update_difference = 0, 0.0
    for index in range(real_steps):
        mdp = original if index < change_step else changed
        action = int(
            action_rng.choice(
                mdp.num_actions,
                p=epsilon_greedy_probabilities(q[state], epsilon),
            )
        )
        pair = (state, action)
        transition = mdp.sample(state, action, environment_rng)
        q[pair] += alpha * q_learning_error(q, pair, transition, gamma)
        model.observe(*pair, *transition, real_step=index + 1, include_untried=plus)
        for _ in range(planning_steps):
            simulated_pair = model.sample_pair(planning_rng)
            next_state, simulated_reward, simulated_done = model.transition(
                *simulated_pair
            )
            bonus = (
                model.exploration_bonus(
                    *simulated_pair, real_step=index + 1, kappa=kappa
                )
                if plus
                else 0.0
            )
            simulated = (next_state, simulated_reward + bonus, simulated_done)
            delta = q_learning_error(q, simulated_pair, simulated, gamma)
            if (
                index >= change_step
                and 0 < model.last_tried[simulated_pair] <= change_step
            ):
                actual_next = int(new_successors[simulated_pair])
                current = (
                    actual_next,
                    changed.rewards[simulated_pair][actual_next] + bonus,
                    bool(changed.terminal[actual_next]),
                )
                if current != simulated:
                    stale_backups += 1
                    corrected = q_learning_error(q, simulated_pair, current, gamma)
                    stale_update_difference += alpha * abs(delta - corrected)
            q[simulated_pair] += alpha * delta
            model_backups += 1
            bonus_sum += bonus
        successor, reward, done = transition
        states[index], actions[index] = state, action
        rewards[index], terminated[index] = reward, done
        goals += int(done)
        if done and index >= change_step and first_changed_goal is None:
            first_changed_goal = index + 1 - change_step
        if (index + 1) % record_every == 0:
            record = (index + 1) // record_every - 1
            scores[record] = goals
            windows[record] = rewards[index + 1 - record_every : index + 1].sum()
        state = mdp.start_state if done else successor
    metric = {
        "layout": layout,
        "method": label,
        "run": run_index,
        "real_samples": real_steps,
        "real_value_updates": real_steps,
        "model_backups": model_backups,
        "stale_observed_model_backups": stale_backups,
        "sum_abs_stale_q_update_difference": stale_update_difference,
        "planning_bonus_sum": bonus_sum,
        "goals_before_change": rewards[:change_step].sum(),
        "goals_after_change": rewards[change_step:].sum(),
        "first_goal_steps_after_change": first_changed_goal,
    }
    arrays = {
        "q": q,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "terminated": terminated,
    }
    return scores, windows, seed_record, metric, arrays, model


def run_prioritized_sweeping(
    mdp,
    prioritized,
    label,
    run_index,
    *,
    base_seed,
    real_steps,
    record_every,
    planning_steps,
    priority_threshold,
    alpha,
    epsilon,
    gamma,
):
    """Run uniform planning or prioritized sweeping with the same task budget."""
    scores = np.zeros(real_steps // record_every)
    backups = np.zeros(real_steps // record_every)
    algorithm_id = 620 + int(prioritized)
    action_rng, environment_rng, stream = make_rngs(base_seed, run_index, algorithm_id)
    sequence = np.random.SeedSequence(base_seed, spawn_key=(run_index, algorithm_id, 2))
    planning_rng = np.random.default_rng(sequence)
    seed_record = {
        "method": label,
        "run": run_index,
        **stream,
        "planning": sequence.state,
    }
    q = np.zeros((mdp.num_states, mdp.num_actions))
    model = DeterministicModel(mdp.num_states, mdp.num_actions)
    queue = PriorityQueue(priority_threshold)
    state, goals, model_backups, model_queries, real_updates = (
        mdp.start_state,
        0,
        0,
        0,
        0,
    )
    rewards, actions = np.zeros(real_steps), np.zeros(real_steps, dtype=int)
    states, terminated = (
        np.zeros(real_steps, dtype=int),
        np.zeros(real_steps, dtype=bool),
    )
    for index in range(real_steps):
        action = int(
            action_rng.choice(
                mdp.num_actions,
                p=epsilon_greedy_probabilities(q[state], epsilon),
            )
        )
        pair = (state, action)
        transition = mdp.sample(state, action, environment_rng)
        model.observe(*pair, *transition, real_step=index + 1)
        error = q_learning_error(q, pair, transition, gamma)
        if prioritized:
            # The sample seeds the queue; its backup is charged to planning.
            queue.push(pair, abs(error))
        else:
            q[pair] += alpha * error
            real_updates += 1
        for _ in range(planning_steps):
            pair = queue.pop() if prioritized else model.sample_pair(planning_rng)
            if pair is None:
                break
            residual = q_learning_error(q, pair, model.transition(*pair), gamma)
            model_queries += 1
            if prioritized and abs(residual) <= priority_threshold:
                continue  # Priority became numerically stale after other backups.
            q[pair] += alpha * residual
            model_backups += 1
            if prioritized:
                # A changed Q(s,.) can affect only model predecessors of s.
                for predecessor in sorted(model.predecessors.get(pair[0], ())):
                    predicted = model.transition(*predecessor)
                    model_queries += 1
                    priority = abs(q_learning_error(q, predecessor, predicted, gamma))
                    queue.push(predecessor, priority)
        next_state, reward, done = transition
        states[index], actions[index] = state, action
        rewards[index], terminated[index] = reward, done
        goals += int(done)
        if (index + 1) % record_every == 0:
            record = (index + 1) // record_every - 1
            scores[record] = goals
            backups[record] = model_backups
        state = mdp.start_state if done else next_state
    metric = {
        "method": label,
        "run": run_index,
        "real_samples": real_steps,
        "real_value_updates": real_updates,
        "model_backups": model_backups,
        "model_queries_including_priority_checks": model_queries,
        "queue_stale_entries_discarded": queue.stale_pops,
        "goals": goals,
    }
    arrays = {
        "q": q,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "terminated": terminated,
    }
    return scores, backups, seed_record, metric, arrays, model
