"""Small finite MDPs with explicit conditional rewards and terminal masks.

Grid actions are 0=up, 1=down, 2=left, 3=right. Random-walk actions are
0=left and 1=right. Terminal rows are absorbing with zero future reward.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TabularMDP:
    P: NDArray
    rewards: NDArray
    terminal: NDArray
    start_state: int = 0

    def __post_init__(self):
        transitions = np.array(self.P, dtype=float, copy=True)
        rewards = np.array(self.rewards, dtype=float, copy=True)
        terminal = np.array(self.terminal, dtype=bool, copy=True)
        if transitions.ndim != 3 or transitions.shape[0] != transitions.shape[2]:
            raise ValueError("P must have shape (states, actions, states).")
        if min(transitions.shape) < 1 or rewards.shape != transitions.shape:
            raise ValueError("rewards must match nonempty P.")
        if terminal.shape != (transitions.shape[0],):
            raise ValueError("terminal must have one flag per state.")
        if (
            not np.isfinite(transitions).all()
            or (transitions < 0).any()
            or not np.allclose(transitions.sum(axis=2), 1)
        ):
            raise ValueError("Every transition row must be a probability distribution.")
        if not np.isfinite(rewards).all():
            raise ValueError("Rewards must be finite.")
        if (
            isinstance(self.start_state, bool)
            or not isinstance(self.start_state, int)
            or not 0 <= self.start_state < transitions.shape[0]
        ):
            raise ValueError("start_state must index a state.")
        for state in np.flatnonzero(terminal):
            expected = np.zeros(transitions.shape[2])
            expected[state] = 1
            if not np.all(transitions[state] == expected) or np.any(
                rewards[state] != 0
            ):
                raise ValueError("Terminal rows must be absorbing with zero rewards.")
        for name, array in (
            ("P", transitions),
            ("rewards", rewards),
            ("terminal", terminal),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def num_states(self) -> int:
        return self.P.shape[0]

    @property
    def num_actions(self) -> int:
        return self.P.shape[1]

    @property
    def expected_rewards(self) -> NDArray:
        return (self.P * self.rewards).sum(axis=2)

    def sample(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        if not 0 <= state < self.num_states or not 0 <= action < self.num_actions:
            raise ValueError("state and action must index the MDP.")
        next_state = int(rng.choice(self.num_states, p=self.P[state, action]))
        return (
            next_state,
            float(self.rewards[state, action, next_state]),
            bool(self.terminal[next_state]),
        )


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve policy evaluation, masking all continuation into terminal states.

    gamma=1 is supported for proper episodic policies; singular continuing
    systems raise NumPy's LinAlgError instead of manufacturing a solution.
    """
    policy = np.asarray(policy, dtype=float)
    if (
        policy.shape != (mdp.num_states, mdp.num_actions)
        or not np.isfinite(policy).all()
        or (policy < 0).any()
        or not np.allclose(policy.sum(axis=1), 1)
    ):
        raise ValueError("policy must contain one action distribution per state.")
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0, 1].")
    transition = np.einsum("sa,san->sn", policy, mdp.P)
    transition = transition * (~mdp.terminal)[None, :]
    reward = (policy * mdp.expected_rewards).sum(axis=1)
    return np.linalg.solve(np.eye(mdp.num_states) - gamma * transition, reward)


def random_walk(num_nonterminal: int = 5) -> TabularMDP:
    if (
        isinstance(num_nonterminal, bool)
        or not isinstance(num_nonterminal, int)
        or num_nonterminal < 1
    ):
        raise ValueError("num_nonterminal must be a positive integer.")
    states = num_nonterminal + 2
    transitions = np.zeros((states, 2, states))
    rewards = np.zeros_like(transitions)
    terminal = np.zeros(states, dtype=bool)
    terminal[[0, -1]] = True
    for state in range(states):
        for action, direction in enumerate((-1, 1)):
            next_state = state if terminal[state] else state + direction
            transitions[state, action, next_state] = 1
            if not terminal[state] and next_state == states - 1:
                rewards[state, action, next_state] = 1
    return TabularMDP(transitions, rewards, terminal, (num_nonterminal + 1) // 2)


def _grid(rows: int, cols: int, *, cliff: bool) -> TabularMDP:
    if any(
        isinstance(size, bool) or not isinstance(size, int) or size < 2
        for size in (rows, cols)
    ):
        raise ValueError("rows and cols must be integers of at least two.")
    states = rows * cols
    transitions = np.zeros((states, 4, states))
    rewards = np.zeros_like(transitions)
    terminal = np.zeros(states, dtype=bool)
    terminal[-1] = True
    if not cliff:
        terminal[0] = True
    start = (rows - 1) * cols if cliff else 1
    for state in range(states):
        row, col = divmod(state, cols)
        for action, (vertical, horizontal) in enumerate(
            ((-1, 0), (1, 0), (0, -1), (0, 1))
        ):
            if terminal[state]:
                next_state, reward = state, 0.0
            else:
                next_row = int(np.clip(row + vertical, 0, rows - 1))
                next_col = int(np.clip(col + horizontal, 0, cols - 1))
                next_state, reward = next_row * cols + next_col, -1.0
                if cliff and next_row == rows - 1 and 0 < next_col < cols - 1:
                    next_state, reward = start, -100.0
            transitions[state, action, next_state] = 1
            rewards[state, action, next_state] = reward
    return TabularMDP(transitions, rewards, terminal, start)


def gridworld(rows: int = 4, cols: int = 4) -> TabularMDP:
    """Bounded grid, opposite-corner terminals, reward -1 per transition."""
    return _grid(rows, cols, cliff=False)


def cliff_walking(rows: int = 4, cols: int = 12) -> TabularMDP:
    """Cliff contact costs -100 and resets to start without terminating."""
    return _grid(rows, cols, cliff=True)
