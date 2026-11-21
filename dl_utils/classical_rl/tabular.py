"""Small finite MDPs with explicit conditional rewards and terminal masks.

Grid actions are 0=up, 1=down, 2=left, 3=right. Random-walk actions are
0=left and 1=right. Terminal rows are absorbing with zero future reward.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TabularMDP:
    """A model with P and rewards indexed as (state, action, next state).

    Both tables have shape (S, A, S). rewards[s, a, n] is the conditional reward
    for reaching n from s under action a. terminal is a boolean (S,) vector.
    """

    P: NDArray
    rewards: NDArray
    terminal: NDArray
    start_state: int = 0

    def __post_init__(self):
        transitions = np.array(self.P, dtype=float, copy=True)
        rewards = np.array(self.rewards, dtype=float, copy=True)
        terminal = np.array(self.terminal, dtype=bool, copy=True)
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
    def num_nonterminal_states(self) -> int:
        return int(np.count_nonzero(~self.terminal))

    @property
    def expected_rewards(self) -> NDArray:
        """Average the conditional rewards over next states to get (S, A)."""
        return (self.P * self.rewards).sum(axis=2)

    def mask_terminal_successors(self, transitions: NDArray) -> NDArray:
        """Zero terminal columns of a state or state-action transition table."""
        return transitions * ~self.terminal

    def sample(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        next_state = int(rng.choice(self.num_states, p=self.P[state, action]))
        return (
            next_state,
            float(self.rewards[state, action, next_state]),
            bool(self.terminal[next_state]),
        )


def _grid(rows: int, cols: int, *, cliff: bool) -> TabularMDP:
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


def gridworld(
    rows: int = 4, cols: int = 4, *, slip_probability: float = 0.0
) -> TabularMDP:
    """Bounded grid with opposite-corner terminals and optional side slip.

    Split the slip probability equally between the two perpendicular moves.
    Each move from a nonterminal state costs one, including a boundary collision
    or entry into a terminal state.
    """
    mdp = _grid(rows, cols, cliff=False)
    if slip_probability == 0:
        return mdp

    perpendicular = mdp.P[:, [2, 2, 0, 0]] + mdp.P[:, [3, 3, 1, 1]]
    transitions = (1 - slip_probability) * mdp.P + (
        slip_probability / 2
    ) * perpendicular
    rewards = np.where((transitions > 0) & ~mdp.terminal[:, None, None], -1.0, 0.0)
    return TabularMDP(transitions, rewards, mdp.terminal, mdp.start_state)


def random_walk(num_nonterminal: int = 5) -> TabularMDP:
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


def cliff_walking(rows: int = 4, cols: int = 12) -> TabularMDP:
    """Cliff contact costs -100 and resets to start without terminating."""
    return _grid(rows, cols, cliff=True)


def maze(*, layout: str = "stationary", changed: bool = False) -> TabularMDP:
    """6x9 deterministic maze, reward +1 on goal entry and zero otherwise.

    Actions are up/down/left/right. For shortcut, a wall initially spans row 3,
    columns 1..8; opening column 8 reveals a shorter route. For blocking, row 3
    initially blocks columns 0..7, then moves to columns 1..8. The environment
    switches after a caller-selected number of real steps, including mid-episode.
    An agent standing in a newly blocked cell can leave it but cannot re-enter.
    """
    rows, cols = 6, 9
    if layout == "stationary":
        walls = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
        start, goal = (2, 0), (0, 8)
    elif layout == "shortcut":
        walls = {(3, col) for col in range(1, 8 if changed else 9)}
        start, goal = (5, 3), (0, 8)
    elif layout == "blocking":
        walls = {(3, col) for col in (range(1, 9) if changed else range(8))}
        start, goal = (5, 3), (0, 8)
    states = rows * cols
    transitions = np.zeros((states, 4, states))
    rewards = np.zeros_like(transitions)
    terminal = np.zeros(states, dtype=bool)
    terminal[goal[0] * cols + goal[1]] = True
    for state in range(states):
        row, col = divmod(state, cols)
        for action, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            target = (max(0, min(rows - 1, row + dr)), max(0, min(cols - 1, col + dc)))
            if terminal[state] or target in walls:
                target = (row, col)
            next_state = target[0] * cols + target[1]
            transitions[state, action, next_state] = 1
            rewards[state, action, next_state] = float(
                terminal[next_state] and not terminal[state]
            )
    return TabularMDP(transitions, rewards, terminal, start[0] * cols + start[1])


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
