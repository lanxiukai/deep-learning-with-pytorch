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

    P: NDArray
    rewards: NDArray
    terminal: NDArray
    start_state: int = 0

    def __post_init__(self):
        for name, dtype in (("P", float), ("rewards", float), ("terminal", bool)):
            array = np.array(getattr(self, name), dtype=dtype, copy=True)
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


def initial_policy_table(
    shape: tuple[int, int], probabilities: ArrayLike | None = None
) -> NDArray:
    """Build an independent (state, action) table from one action row or a full policy."""
    if probabilities is None:
        return np.full(shape, 1 / shape[1])
    policy = np.broadcast_to(np.asarray(probabilities, dtype=float), shape)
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
    states = np.arange(len(next_states))
    terminal = np.zeros(len(states), dtype=bool)
    terminal[terminals] = True
    next_states = np.where(terminal[:, None], states[:, None], next_states)
    transitions = (next_states[..., None] == states).astype(float)  # (S, A, S)
    return transitions, terminal


def _from_action_rewards(
    transitions: NDArray, action_rewards: NDArray | float, terminal: NDArray, start: int
) -> TabularMDP:
    """Assign each move's reward to its reachable successors."""
    move_rewards = np.where(terminal[:, None], 0.0, action_rewards)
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
    return _from_action_rewards(transitions, -1.0, terminal, start=1)


def random_walk(num_nonterminal: int = 5) -> TabularMDP:
    goal = num_nonterminal + 1
    next_states = np.arange(goal + 1)[:, None] + (-1, 1)
    transitions, terminal = _move_transitions(next_states, [0, goal])
    return _from_action_rewards(transitions, next_states == goal, terminal, goal // 2)


def cliff_walking(rows: int = 4, cols: int = 12) -> TabularMDP:
    """Cliff contact costs -100 and resets to start without terminating."""
    start, goal = (rows - 1) * cols, rows * cols - 1
    targets = _grid_successors(rows, cols)
    falls = (start < targets) & (targets < goal)  # bottom-row cliff cells
    next_states = np.where(falls, start, targets)
    transitions, terminal = _move_transitions(next_states, [goal])
    move_rewards = np.where(falls, -100.0, -1.0)
    return _from_action_rewards(transitions, move_rewards, terminal, start)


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
    return _from_action_rewards(transitions, next_states == goal, terminal, start)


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
    transitions[:4, 0, 4] = 1
    rewards[:4, 0, 4] = (0.65, 0.25, 0.25, 0.4)
    for state in range(3):
        transitions[state, 1, state + 1] = 1
    transitions[3, 1, 4:] = (0.75, 0.25)
    rewards[3, 1, 4] = 1.6
    for state in (4, 5):
        transitions[state, :, state] = 1
    return TabularMDP(transitions, rewards, terminal)
