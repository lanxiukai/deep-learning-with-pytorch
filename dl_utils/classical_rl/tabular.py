"""Small finite MDPs with explicit conditional rewards and terminal masks.

Grid actions are 0=up, 1=down, 2=left, 3=right. Random-walk actions are
0=left and 1=right. Terminal rows are absorbing with zero future reward.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TabularMDP:
    """A model with P and rewards indexed as (state, action, next state).

    Both tables have shape (S, A, S). rewards[s, a, n] is the conditional reward
    for reaching n from s under action a. terminal is a boolean (S,) vector.
    """

    P: NDArray  # (S, A, S) [state, action, next state]
    rewards: NDArray  # (S, A, S) [reward per transition]
    terminal: NDArray  # (S,) bool [terminal state mask]
    start_state: int = 0

    def __post_init__(self):
        # Independent, read-only copies in the specified dtypes
        for name, dtype in (("P", float), ("rewards", float), ("terminal", bool)):
            array = np.array(getattr(self, name), dtype=dtype, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)  # Initialize a frozen field

    @property
    def num_states(self) -> int:
        return self.P.shape[0]  # S [current state]

    @property
    def num_actions(self) -> int:
        return self.P.shape[1]  # A [action]

    @property
    def num_nonterminal_states(self) -> int:
        # ~self.terminal (S,) bool [True for nonterminal states]
        return int(np.count_nonzero(~self.terminal))

    @property
    def expected_rewards(self) -> NDArray:
        """Average the conditional rewards over next states to get (S, A)."""
        # r_bar[s, a] = sum_n P[s, a, n] * rewards[s, a, n]
        # (S, A, S) * (S, A, S) -> sum over next state -> (S, A)
        return (self.P * self.rewards).sum(axis=2)

    def mask_terminal_successors(self, transitions: NDArray) -> NDArray:
        """Zero terminal columns of a state or state-action transition table."""
        # transitions (S, S) or (S, A, S), last axis next state
        # ~self.terminal (S,) broadcasts over the leading axes
        return transitions * ~self.terminal

    def sample(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        # self.P[state, action] (S,) [next-state probabilities]
        next_state = int(rng.choice(self.num_states, p=self.P[state, action]))
        return (
            next_state,
            float(self.rewards[state, action, next_state]),  # r(s, a, next_state)
            bool(self.terminal[next_state]),
        )


def initial_policy_table(
    shape: tuple[int, int], probabilities: ArrayLike | None = None
) -> NDArray:
    """Build an independent (state, action) table from one action row or a full policy."""
    # shape (S, A) [state, action]
    if probabilities is None:
        return np.full(shape, 1 / shape[1])  # pi(a | s) = 1 / A
    # Shared action row (A,) or (1, A), or full policy (S, A)
    policy = np.broadcast_to(np.asarray(probabilities, dtype=float), shape)  # (S, A)
    # (S, A) / (S, 1) row sums -> (S, A)
    return policy / policy.sum(axis=1, keepdims=True)


def _grid_successors(rows: int, cols: int) -> NDArray:
    """Return the bounded successor of each state for up, down, left and right."""
    row, col = np.indices((rows, cols))
    next_row = np.clip(row[..., None] + (-1, 1, 0, 0), 0, rows - 1)
    next_col = np.clip(col[..., None] + (0, 0, -1, 1), 0, cols - 1)
    return (next_row * cols + next_col).reshape(rows * cols, 4)


def _move_transitions(
    next_states: NDArray, terminals: list[int]
) -> tuple[NDArray, NDArray]:
    """Expand successors (S, A) into a transition table with absorbing terminals."""
    # next_states (S, A) [successor index per state and action]
    states = np.arange(len(next_states))  # (S,) [state indices]
    terminal = np.zeros(len(states), dtype=bool)  # (S,) [terminal state mask]
    terminal[terminals] = True  # terminals list[int] [terminal state indices]
    # For terminal state s, set next_states[s, a] = s for every action a
    # (S, 1) columns broadcast across actions -> next_states (S, A)
    next_states = np.where(terminal[:, None], states[:, None], next_states)
    # One successor index per (s, a) -> one-hot vector over next states
    # transitions[s, a, n] = 1[n == next_states[s, a]]
    # (S, A, 1) == (S,) -> (S, A, S) [state, action, next state]
    transitions = (next_states[..., None] == states).astype(float)
    return transitions, terminal


def _from_expected_rewards(
    transitions: NDArray,
    expected_rewards: NDArray | float,
    terminal: NDArray,
    start: int,
) -> TabularMDP:
    """Assign each move's reward to its reachable successors."""
    # transitions (S, A, S) [state, action, next state]
    # expected_rewards broadcastable to (S, A), terminal (S,) [source state]
    # terminal[:, None] (S, 1) masks rewards from terminal source states
    move_rewards = np.where(
        terminal[:, None], 0.0, expected_rewards
    )  # (S, 1) or (S, A)
    # (S, 1, 1) or (S, A, 1) -> (S, A, S), with rewards only where P > 0
    rewards = np.where(transitions > 0, move_rewards[..., None], 0.0)
    return TabularMDP(transitions, rewards, terminal, start)


def gridworld(
    rows: int = 4, cols: int = 4, *, slip_probability: float = 0.0
) -> TabularMDP:
    """Bounded grid with opposite-corner terminals and optional side slip.

    Split the slip probability equally between the two perpendicular moves.
    Each move from a nonterminal state costs one, including a boundary collision
    or entry into a terminal state.
    """
    transitions, terminal = _move_transitions(_grid_successors(rows, cols), [0, -1])
    if slip_probability != 0:
        side_slip = (slip_probability / 2) * (
            transitions[:, [2, 2, 0, 0]] + transitions[:, [3, 3, 1, 1]]
        )
        transitions = (1 - slip_probability) * transitions + side_slip
    return _from_expected_rewards(transitions, -1.0, terminal, start=1)


def random_walk(num_nonterminal: int = 5) -> TabularMDP:
    """Return a TabularMDP for a line with num_nonterminal interior states.

    Start at the midpoint rounded down. Each action from an interior state
    moves one step in the chosen direction. A stochastic policy makes the
    walk random by sampling left or right actions. Either endpoint ends the
    episode. Entering the right endpoint earns 1. All other rewards are 0.
    """
    goal = num_nonterminal + 1  # right terminal index, S = goal + 1
    # (S, 1) + (2,) -> (S, 2) [left, right]
    next_states = np.arange(goal + 1)[:, None] + (-1, 1)
    transitions, terminal = _move_transitions(next_states, [0, goal])
    # (S, 2) reward mask for entering the right terminal, midpoint start
    return _from_expected_rewards(transitions, next_states == goal, terminal, goal // 2)


def cliff_walking(rows: int = 4, cols: int = 12) -> TabularMDP:
    """Cliff contact costs -100 and resets to start without terminating."""
    start, goal = (rows - 1) * cols, rows * cols - 1
    targets = _grid_successors(rows, cols)
    falls = (start < targets) & (targets < goal)  # bottom-row cliff cells
    next_states = np.where(falls, start, targets)
    transitions, terminal = _move_transitions(next_states, [goal])
    move_rewards = np.where(falls, -100.0, -1.0)
    return _from_expected_rewards(transitions, move_rewards, terminal, start)


def maze(*, layout: str = "stationary", changed: bool = False) -> TabularMDP:
    """6x9 deterministic maze, reward +1 on goal entry and zero otherwise.

    Actions are up/down/left/right. For shortcut, a wall initially spans row 3,
    columns 1..8; opening column 8 reveals a shorter route. For blocking, row 3
    initially blocks columns 0..7, then moves to columns 1..8. The environment
    switches after a caller-selected number of real steps, including mid-episode.
    An agent standing in a newly blocked cell can leave it but cannot re-enter.
    """
    cells = np.arange(6 * 9).reshape(6, 9)
    goal = int(cells[0, -1])
    if layout == "stationary":
        start = int(cells[2, 0])
        wall_cells = [(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)]
        walls = [cells[position] for position in wall_cells]
    else:
        start = int(cells[5, 3])
        walls = {
            "shortcut": cells[3, 1:-1] if changed else cells[3, 1:],
            "blocking": cells[3, 1:] if changed else cells[3, :-1],
        }[layout]
    targets = _grid_successors(*cells.shape)
    next_states = np.where(np.isin(targets, walls), cells.reshape(-1, 1), targets)
    transitions, terminal = _move_transitions(next_states, [goal])
    return _from_expected_rewards(transitions, next_states == goal, terminal, start)
