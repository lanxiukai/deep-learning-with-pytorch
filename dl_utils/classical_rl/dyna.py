"""Dyna model learning and tabular planning runs."""

import numpy as np

from dl_utils.classical_rl.planning import (
    DeterministicModel,
    PriorityQueue,
    model_state,
)
from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import exact_policy_value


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
        next_state, reward, done = mdp.sample(state, action, environment_rng)
        # Real experience: standard terminal-masked Q-learning.
        target = reward + gamma * (not done) * q[next_state].max()
        q[state, action] += alpha * (target - q[state, action])
        model.observe(state, action, next_state, reward, done, real_step=index + 1)
        for _ in range(planning_steps):
            simulated_state, simulated_action = model.sample_pair(planning_rng)
            successor, simulated_reward, simulated_done = model.transition(
                simulated_state, simulated_action
            )
            target = (
                simulated_reward + gamma * (not simulated_done) * q[successor].max()
            )
            q[simulated_state, simulated_action] += alpha * (
                target - q[simulated_state, simulated_action]
            )
            model_updates += 1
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
    arrays = dict(
        q=q,
        states=states,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        **model_state(model),
    )
    return scores, seed_record, metric, arrays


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
    for index in range(real_steps):
        mdp = original if index < change_step else changed
        action = int(
            action_rng.choice(
                mdp.num_actions,
                p=epsilon_greedy_probabilities(q[state], epsilon),
            )
        )
        successor, reward, done = mdp.sample(state, action, environment_rng)
        # Real reward remains unmodified for both methods.
        target = reward + gamma * (not done) * q[successor].max()
        q[state, action] += alpha * (target - q[state, action])
        model.observe(
            state,
            action,
            successor,
            reward,
            done,
            real_step=index + 1,
            include_untried=plus,
        )
        for _ in range(planning_steps):
            simulated_state, simulated_action = model.sample_pair(planning_rng)
            next_state, simulated_reward, simulated_done = model.transition(
                simulated_state, simulated_action
            )
            bonus = (
                model.exploration_bonus(
                    simulated_state,
                    simulated_action,
                    real_step=index + 1,
                    kappa=kappa,
                )
                if plus
                else 0.0
            )
            target = (
                simulated_reward
                + bonus
                + gamma * (not simulated_done) * q[next_state].max()
            )
            q[simulated_state, simulated_action] += alpha * (
                target - q[simulated_state, simulated_action]
            )
            model_backups += 1
            bonus_sum += bonus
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
        "planning_bonus_sum": bonus_sum,
        "goals_before_change": rewards[:change_step].sum(),
        "goals_after_change": rewards[change_step:].sum(),
        "first_goal_steps_after_change": first_changed_goal,
    }
    arrays = dict(
        q=q,
        states=states,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        **model_state(model),
    )
    return scores, windows, seed_record, metric, arrays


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
        next_state, reward, done = mdp.sample(state, action, environment_rng)
        model.observe(state, action, next_state, reward, done, real_step=index + 1)
        target = reward + gamma * (not done) * q[next_state].max()
        if prioritized:
            # The sample seeds the queue; its backup is charged to planning.
            queue.push((state, action), abs(target - q[state, action]))
        else:
            q[state, action] += alpha * (target - q[state, action])
            real_updates += 1
        for _ in range(planning_steps):
            pair = queue.pop() if prioritized else model.sample_pair(planning_rng)
            if pair is None:
                break
            simulated_state, simulated_action = pair
            successor, simulated_reward, simulated_done = model.transition(*pair)
            model_queries += 1
            target = (
                simulated_reward + gamma * (not simulated_done) * q[successor].max()
            )
            residual = target - q[simulated_state, simulated_action]
            if prioritized and abs(residual) <= priority_threshold:
                continue  # Priority became numerically stale after other backups.
            q[simulated_state, simulated_action] += alpha * residual
            model_backups += 1
            if prioritized:
                # A changed Q(s,.) can affect only model predecessors of s.
                for predecessor in sorted(model.predecessors.get(simulated_state, ())):
                    predecessor_state, predecessor_action = predecessor
                    successor, predecessor_reward, predecessor_done = model.transition(
                        *predecessor
                    )
                    model_queries += 1
                    predecessor_target = (
                        predecessor_reward
                        + gamma * (not predecessor_done) * q[successor].max()
                    )
                    queue.push(
                        predecessor,
                        abs(
                            predecessor_target
                            - q[predecessor_state, predecessor_action]
                        ),
                    )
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
    arrays = dict(
        q=q,
        states=states,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        **model_state(model),
    )
    return scores, backups, seed_record, metric, arrays
