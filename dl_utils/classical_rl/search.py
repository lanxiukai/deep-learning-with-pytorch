"""A finite search task, exact oracle, and UCT statistics; no experiment loop."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.policies import random_argmax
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
