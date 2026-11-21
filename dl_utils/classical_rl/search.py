"""A finite search task, exact oracle, and UCT statistics; no experiment loop."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.policies import random_argmax
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import TabularMDP


def delayed_path() -> TabularMDP:
    """Three zero-reward advances precede a stochastic final prize.

    Action 0 exits early for 0.65 at root, 0.25 in the corridor, or 0.4 at its
    end. Action 1 advances; at state 3 it yields 1.6 with probability 0.75 and
    zero otherwise. States 4/5 terminate. A uniform continuation policy makes
    the long path look worse than its optimal continuation does.
    """
    transitions = np.zeros((6, 2, 6))
    rewards = np.zeros_like(transitions)
    terminal = np.array([False] * 4 + [True, True])
    for state in range(4):
        transitions[state, 0, 4] = 1
        rewards[state, 0, 4] = (0.65, 0.25, 0.25, 0.4)[state]
        if state < 3:
            transitions[state, 1, state + 1] = 1
        else:
            transitions[state, 1, 4:] = (0.75, 0.25)
            rewards[state, 1, 4] = 1.6
    for state in (4, 5):
        transitions[state, :, state] = 1
    return TabularMDP(transitions, rewards, terminal)


def finite_horizon_oracle(
    mdp: TabularMDP, horizon: int, gamma: float
) -> tuple[NDArray, NDArray]:
    """Exact backward induction with zero value at the declared depth limit."""
    values = np.zeros((horizon + 1, mdp.num_states))
    action_values = np.zeros((horizon + 1, mdp.num_states, mdp.num_actions))
    for depth in range(1, horizon + 1):
        action_values[depth] = (
            mdp.P
            * (mdp.rewards + gamma * (~mdp.terminal) * values[depth - 1][None, None, :])
        ).sum(axis=2)
        values[depth] = action_values[depth].max(axis=1)
    return values, action_values


@dataclass
class SearchNode:
    """History-tree node; an action may have several sampled outcome children."""

    state: int
    num_actions: int
    visits: int = 0
    children: dict[tuple[int, int], SearchNode] = field(default_factory=dict)

    def __post_init__(self):
        self.edge_visits = np.zeros(self.num_actions, dtype=int)
        self.edge_returns = np.zeros(self.num_actions)

    def select_uct(self, rng: np.random.Generator, exploration: float) -> int:
        untried = np.flatnonzero(self.edge_visits == 0)
        if len(untried):
            return int(rng.choice(untried))
        scores = self.edge_returns / self.edge_visits + exploration * np.sqrt(
            np.log(self.visits) / self.edge_visits
        )
        return random_argmax(scores, rng)

    def root_action(self, rng: np.random.Generator) -> int:
        """The final decision uses maximum edge visits, with uniform exact ties."""
        return random_argmax(self.edge_visits, rng)


def backup(
    path: list[tuple[SearchNode, int, float]], *, gamma: float, leaf_value: float = 0.0
) -> None:
    """Each edge receives its own discounted suffix, not the root's return."""
    value = leaf_value
    for node, action, reward in reversed(path):
        value = reward + gamma * value
        node.visits += 1
        node.edge_visits[action] += 1
        node.edge_returns[action] += value


def run_rollout(
    mdp,
    oracle_q,
    budget,
    run_index,
    *,
    base_seed,
    episodes_per_run,
    horizon,
    gamma,
):
    """Run fresh action rollouts and collect fixed-budget episode results."""
    returns = np.zeros(episodes_per_run)
    optimal = np.zeros(episodes_per_run)
    model_cost = np.zeros(episodes_per_run)
    algorithm_id = 700 + budget
    action_rng, environment_rng, stream = make_rngs(base_seed, run_index, algorithm_id)
    sequence = np.random.SeedSequence(base_seed, spawn_key=(run_index, algorithm_id, 2))
    simulation_rng = np.random.default_rng(sequence)
    seed_record = {
        "budget": budget,
        "run": run_index,
        **stream,
        "simulation": sequence.state,
    }
    root_actions, actual_steps, simulations = (
        np.zeros(episodes_per_run, dtype=int),
        np.zeros(episodes_per_run, dtype=int),
        np.zeros(episodes_per_run, dtype=int),
    )
    root_scores = np.zeros((episodes_per_run, mdp.num_actions))
    for episode in range(episodes_per_run):
        state, episode_return, calls, completed_simulations = (
            mdp.start_state,
            0.0,
            0,
            0,
        )
        for real_depth in range(horizon):
            remaining = horizon - real_depth
            counts, totals = (
                np.zeros(mdp.num_actions, dtype=int),
                np.zeros(mdp.num_actions),
            )
            decision_calls = 0
            if budget:
                # Round-robin first actions; every continuation uses the same fixed policy.
                while decision_calls + remaining <= budget:
                    first_action = completed_simulations % mdp.num_actions
                    simulated_state, simulated_return, discount = (
                        state,
                        0.0,
                        1.0,
                    )
                    for depth in range(remaining):
                        simulated_action = (
                            first_action
                            if depth == 0
                            else int(simulation_rng.integers(mdp.num_actions))
                        )
                        simulated_state, reward, done = mdp.sample(
                            simulated_state, simulated_action, simulation_rng
                        )
                        decision_calls += 1
                        simulated_return += discount * reward
                        discount *= gamma
                        if done:
                            break
                    counts[first_action] += 1
                    totals[first_action] += simulated_return
                    completed_simulations += 1
                scores = totals / np.maximum(counts, 1)
                action = random_argmax(scores, action_rng)
            else:
                scores = np.zeros(mdp.num_actions)
                action = int(action_rng.integers(mdp.num_actions))
            if real_depth == 0:
                root_actions[episode], root_scores[episode] = action, scores
                optimal[episode] = float(
                    oracle_q[horizon, state, action] == oracle_q[horizon, state].max()
                )
            calls += decision_calls
            # Only this sample is a real environment interaction.
            state, reward, done = mdp.sample(state, action, environment_rng)
            episode_return += gamma**real_depth * reward
            actual_steps[episode] += 1
            if done:
                break
        returns[episode] = episode_return
        model_cost[episode] = calls
        simulations[episode] = completed_simulations
    metric = {
        "budget": budget,
        "run": run_index,
        "mean_discounted_return": returns.mean(),
        "optimal_root_action_share": optimal.mean(),
        "actual_environment_samples": actual_steps.sum(),
        "simulation_model_calls": model_cost.sum(),
        "completed_rollouts": simulations.sum(),
    }
    arrays = {
        "discounted_returns": returns,
        "optimal_root_action": optimal,
        "root_actions": root_actions,
        "root_scores": root_scores,
        "actual_steps": actual_steps,
        "simulation_model_calls": model_cost,
        "completed_rollouts": simulations,
    }
    return seed_record, metric, arrays


def run_mcts(
    mdp,
    oracle_q,
    method,
    budget,
    run_index,
    *,
    base_seed,
    episodes_per_run,
    horizon,
    gamma,
    uct_exploration,
):
    """Evaluate fresh history-tree searches or their rollout alternatives."""
    returns = np.zeros(episodes_per_run)
    optimal = np.zeros(episodes_per_run)
    model_calls = np.zeros(episodes_per_run)
    method_id = {"none": 0, "rollout": 1, "uct": 2}[method]
    algorithm_id = 710 + method_id * 1000 + budget
    action_rng, environment_rng, stream = make_rngs(base_seed, run_index, algorithm_id)
    sequence = np.random.SeedSequence(base_seed, spawn_key=(run_index, algorithm_id, 2))
    simulation_rng = np.random.default_rng(sequence)
    seed_record = {
        "method": method,
        "budget": budget,
        "run": run_index,
        **stream,
        "simulation": sequence.state,
    }
    root_actions, actual_steps, simulations = (
        np.zeros(episodes_per_run, dtype=int) for _ in range(3)
    )
    root_visits = np.zeros((episodes_per_run, mdp.num_actions), dtype=int)
    root_returns = np.zeros((episodes_per_run, mdp.num_actions))
    last_tree = None
    for episode in range(episodes_per_run):
        state, episode_return, calls, simulation_count = (
            mdp.start_state,
            0.0,
            0,
            0,
        )
        for real_depth in range(horizon):
            remaining = horizon - real_depth
            decision_calls = 0
            root = SearchNode(state, mdp.num_actions)
            if method == "uct":
                # Reserve a whole remaining-depth trajectory before a new simulation.
                while decision_calls + remaining <= budget:
                    node, simulated_state, depth, done = root, state, 0, False
                    path = []
                    # Selection: UCT chooses actions; the model samples chance outcomes.
                    while depth < remaining and not done:
                        action = node.select_uct(action_rng, uct_exploration)
                        next_state, reward, done = mdp.sample(
                            simulated_state, action, simulation_rng
                        )
                        decision_calls += 1
                        path.append((node, action, reward))
                        depth += 1
                        key = (action, next_state)
                        if key not in node.children:
                            # Expansion: a sampled outcome creates a new history child.
                            node.children[key] = SearchNode(next_state, mdp.num_actions)
                            node = node.children[key]
                            simulated_state = next_state
                            break
                        node = node.children[key]
                        simulated_state = next_state
                    # Simulation: the same fixed uniform rollout used by the baseline.
                    suffix, discount = 0.0, 1.0
                    while depth < remaining and not done:
                        action = int(simulation_rng.integers(mdp.num_actions))
                        simulated_state, reward, done = mdp.sample(
                            simulated_state, action, simulation_rng
                        )
                        decision_calls += 1
                        suffix += discount * reward
                        discount *= gamma
                        depth += 1
                    # Backup: G_k = r_(k+1) + gamma*G_(k+1), separately at each edge.
                    backup(path, gamma=gamma, leaf_value=suffix)
                    simulation_count += 1
                action = root.root_action(action_rng)
                last_tree = root
            elif method == "rollout":
                counts, totals = (
                    np.zeros(mdp.num_actions, dtype=int),
                    np.zeros(mdp.num_actions),
                )
                completed = 0
                while decision_calls + remaining <= budget:
                    first_action = completed % mdp.num_actions
                    simulated_state, value, discount = state, 0.0, 1.0
                    for depth in range(remaining):
                        simulated_action = (
                            first_action
                            if depth == 0
                            else int(simulation_rng.integers(mdp.num_actions))
                        )
                        simulated_state, reward, done = mdp.sample(
                            simulated_state, simulated_action, simulation_rng
                        )
                        decision_calls += 1
                        value += discount * reward
                        discount *= gamma
                        if done:
                            break
                    counts[first_action] += 1
                    totals[first_action] += value
                    completed += 1
                action = random_argmax(totals / np.maximum(counts, 1), action_rng)
                root.edge_visits[:], root.edge_returns[:] = counts, totals
                simulation_count += completed
            else:
                action = int(action_rng.integers(mdp.num_actions))
            if real_depth == 0:
                root_actions[episode] = action
                root_visits[episode], root_returns[episode] = (
                    root.edge_visits,
                    root.edge_returns,
                )
                optimal[episode] = float(
                    oracle_q[horizon, state, action] == oracle_q[horizon, state].max()
                )
            calls += decision_calls
            state, reward, done = mdp.sample(state, action, environment_rng)
            episode_return += gamma**real_depth * reward
            actual_steps[episode] += 1
            if done:
                break
        returns[episode], model_calls[episode] = (
            episode_return,
            calls,
        )
        simulations[episode] = simulation_count
    metric = {
        "method": method,
        "budget": budget,
        "run": run_index,
        "mean_discounted_return": returns.mean(),
        "optimal_root_action_share": optimal.mean(),
        "actual_environment_samples": actual_steps.sum(),
        "simulation_model_calls": model_calls.sum(),
        "completed_simulations": simulations.sum(),
    }
    arrays = {
        "discounted_returns": returns,
        "optimal_root_action": optimal,
        "root_actions": root_actions,
        "root_edge_visits": root_visits,
        "root_edge_returns": root_returns,
        "actual_steps": actual_steps,
        "simulation_model_calls": model_calls,
        "completed_simulations": simulations,
    }
    return seed_record, metric, arrays, last_tree
