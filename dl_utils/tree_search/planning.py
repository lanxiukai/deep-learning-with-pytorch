"""Uniform rollout and UCT planning in a sampled finite MDP."""

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.classical_rl.tabular import TabularMDP


class UCTNode:
    """Outgoing edge statistics for one history in the search tree."""

    def __init__(self, num_actions: int):
        self.visits = np.zeros(num_actions, dtype=int)
        self.value_sums = np.zeros(num_actions)
        self.children: dict[tuple[int, int], UCTNode] = {}

    def select_uct(self, exploration: float) -> int:
        unvisited = np.flatnonzero(self.visits == 0)
        if len(unvisited):
            return int(unvisited[0])
        means = self.value_sums / self.visits
        bonus = np.sqrt(np.log(self.visits.sum()) / self.visits)
        return int(np.argmax(means + exploration * bonus))


def search_root(
    mdp: TabularMDP,
    start_state: int,
    rng: np.random.Generator,
    *,
    method: str,
    model_calls: int,
    horizon: int,
    gamma: float,
    exploration: float = 1.0,
    tail_values: NDArray | None = None,
) -> tuple[int | None, UCTNode]:
    """Recommend one root action. Each sampled transition costs one model call.

    Both methods roll out uniformly beyond the tree. A terminal state has
    zero continuation. A depth cutoff uses the supplied value or zero.
    Only trajectories that reach either boundary contribute a return.
    """
    if method not in ("rollout", "uct") or model_calls < 0 or horizon < 1:
        raise ValueError(
            "Use rollout or uct, a nonnegative budget and a positive horizon."
        )
    root = UCTNode(mdp.num_actions)
    if mdp.terminal[start_state]:
        return None, root

    remaining = model_calls
    while remaining:
        state = start_state
        terminated = False
        node = root
        path, rewards = [], []
        expansion = None
        for _ in range(min(horizon, remaining)):
            if node is None:
                action = int(rng.integers(mdp.num_actions))
            elif method == "uct":
                action = node.select_uct(exploration)
            else:
                action = int(root.visits.sum()) % mdp.num_actions

            state, reward, terminated = mdp.sample(state, action, rng)
            rewards.append(reward)
            if node is not None:
                path.append((node, action))
                key = (action, state)  # A stochastic edge can have several successors.
                child = node.children.get(key)
                if method == "uct" and child is None and not terminated:
                    expansion = (node, key)
                node = child  # On a new edge the rest of this simulation is a rollout.
            if terminated:
                break

        remaining -= len(rewards)
        if not terminated and len(rewards) < horizon:
            break  # The budget ended mid-trajectory.
        if expansion is not None:
            parent, key = expansion
            parent.children[key] = UCTNode(mdp.num_actions)
        tail = 0.0 if terminated or tail_values is None else tail_values[state]
        returns = discounted_returns(rewards, gamma, tail_value=tail)
        for (parent, action), value in zip(path, returns):
            parent.visits[action] += 1
            parent.value_sums[action] += value

    visited = np.flatnonzero(root.visits)
    if not len(visited):
        return int(rng.integers(mdp.num_actions)), root
    if method == "uct":
        return int(root.visits.argmax()), root
    means = root.value_sums[visited] / root.visits[visited]
    return int(visited[means.argmax()]), root
