"""Finite-horizon planning, rollout lookahead, and UCT search."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP
from dl_utils.classical_rl.tabular_updates import discounted_target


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

    def select_uct(self, exploration: float) -> int:
        untried = np.flatnonzero(self.edge_visits == 0)
        if len(untried):
            return int(untried[0])
        scores = self.edge_returns / self.edge_visits + exploration * np.sqrt(
            np.log(self.visits) / self.edge_visits
        )
        return int(scores.argmax())

    def root_action(self) -> int:
        """The final decision uses maximum edge visits, breaking ties in action order."""
        return int(self.edge_visits.argmax())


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


def search_root(mdp, state, horizon, budget, rng, *, method, gamma, exploration=0.8):
    """Spend exactly budget model transitions at one decision, with a zero leaf value."""
    if method not in ("rollout", "uct") or horizon < 1 or budget < 0:
        raise ValueError(
            "Expected rollout or uct, a positive horizon and a nonnegative budget."
        )
    root = SearchNode(state, mdp.num_actions)
    calls = 0
    while calls < budget:
        node = root
        simulated_state = state
        path = []
        expansion = None
        tail_rewards = []
        # Both methods simulate the same horizon. UCT grows one history node,
        # then follows the same uniform continuation as a flat rollout.
        for depth in range(horizon):
            if node is None:
                action = int(rng.integers(mdp.num_actions))
            elif method == "rollout":
                action = root.visits % mdp.num_actions
            else:
                action = node.select_uct(exploration)
            successor, reward, done = mdp.sample(simulated_state, action, rng)
            calls += 1
            if node is None:
                tail_rewards.append(reward)
            else:
                path.append((node, action, reward))
                key = (action, successor)
                if method == "uct" and key not in node.children:
                    expansion = (node, key)
                node = node.children.get(key) if method == "uct" else None
            simulated_state = successor
            if done or depth + 1 == horizon:
                if expansion is not None:
                    parent, edge = expansion
                    parent.children[edge] = SearchNode(edge[1], mdp.num_actions)
                tail = discounted_target(tail_rewards, gamma)
                backup(path, gamma=gamma, leaf_value=tail)
                break
            if calls == budget:
                break  # The final unfinished simulation has no return to back up.

    if root.visits == 0:
        action = int(rng.integers(mdp.num_actions))
    elif method == "uct":
        action = root.root_action()
    else:
        means = np.divide(
            root.edge_returns,
            root.edge_visits,
            out=np.full(mdp.num_actions, -np.inf),
            where=root.edge_visits > 0,
        )
        action = int(means.argmax())
    return action, root, calls


def search_episode(
    mdp,
    oracle_q,
    horizon,
    budget,
    search_rng,
    environment_rng,
    *,
    method,
    gamma,
    exploration,
):
    """Replan after each real action. Record the initial root separately."""
    state = mdp.start_state
    total_return, real_steps, model_calls = 0.0, 0, 0
    result = {}
    while True:
        action, root, calls = search_root(
            mdp,
            state,
            horizon - real_steps,
            budget,
            search_rng,
            method=method,
            gamma=gamma,
            exploration=exploration,
        )
        model_calls += calls
        if real_steps == 0:
            q = oracle_q[horizon, state]
            result = {
                "root_action": action,
                "root_edge_visits": root.edge_visits,
                "root_edge_returns": root.edge_returns,
                "root_model_calls": calls,
                "root_action_value": q[action],
                "optimal_root_action": q[action] == q.max(),
            }
        state, reward, done = mdp.sample(state, action, environment_rng)
        total_return += gamma**real_steps * reward
        real_steps += 1
        if done or real_steps == horizon:
            return {
                **result,
                "discounted_return": total_return,
                "real_steps": real_steps,
                "model_calls": model_calls,
            }
