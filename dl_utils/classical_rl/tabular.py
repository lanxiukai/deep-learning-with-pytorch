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

    def mask_terminal_next_states(self, transitions: NDArray) -> NDArray:
        """Zero terminal columns of a state or state-action transition table."""
        # transitions (S, S) or (S, A, S), last axis next state
        # ~self.terminal (S,) broadcasts over the leading axes
        return transitions * ~self.terminal

    def sample(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[int, float, bool]:
        # state = S_t, action = A_t [integer indices for one transition]
        # self.P[state, action] (S,) [next-state probabilities]
        next_state = int(rng.choice(self.num_states, p=self.P[state, action]))
        return (
            next_state,  # () int [sampled S_{t+1}]
            float(self.rewards[state, action, next_state]),  # () float [R_{t+1}]
            bool(self.terminal[next_state]),  # () bool [terminal flag for S_{t+1}]
        )


def average_action_model(
    rewards: NDArray, transitions: NDArray, policy: NDArray
) -> tuple[NDArray, NDArray]:
    """Average the action axis of both model tables under the given policy."""
    return (policy * rewards).sum(axis=1), np.einsum("sa,san->sn", policy, transitions)


def policy_model(mdp: TabularMDP, policy: NDArray) -> tuple[NDArray, NDArray]:
    """Return policy rewards and terminal-masked transitions."""
    rewards, transitions = average_action_model(mdp.expected_rewards, mdp.P, policy)
    return rewards, mdp.mask_terminal_next_states(transitions)


def action_model(mdp: TabularMDP, gamma: float) -> tuple[NDArray, NDArray]:
    """Prepare rewards (S, A) and discounted, masked transitions (S, A, S)."""
    return mdp.expected_rewards, gamma * mdp.mask_terminal_next_states(mdp.P)


def select_action_model(
    model: tuple[NDArray, NDArray], actions: NDArray
) -> tuple[NDArray, NDArray]:
    """Select the model for the given action indices."""
    # actions: (S,) [action index per state]
    rewards, continuation = model  # (S, A), (S, A, S)
    states = np.arange(len(actions))  # (S,) [state indices]
    # (s, actions[s]) pairs -> rewards (S,), continuation (S, S)
    return rewards[states, actions], continuation[states, actions]


def _grid_next_states(rows: int, cols: int) -> NDArray:
    """Return the next state for each grid cell and action, clipped to the grid."""
    row, col = np.indices((rows, cols))
    next_row = np.clip(row[..., None] + (-1, 1, 0, 0), 0, rows - 1)
    next_col = np.clip(col[..., None] + (0, 0, -1, 1), 0, cols - 1)
    return (next_row * cols + next_col).reshape(rows * cols, 4)


def _move_transitions(
    next_states: NDArray, terminals: list[int]
) -> tuple[NDArray, NDArray]:
    """Expand next-state indices into a transition table with absorbing terminals."""
    # next_states (S, A) [next-state index per state and action]
    states = np.arange(len(next_states))  # (S,) [state indices]
    terminal = np.zeros(len(states), dtype=bool)  # (S,) [terminal state mask]
    terminal[terminals] = True  # terminals list[int] [terminal state indices]
    # For terminal state s, set next_states[s, a] = s for every action a
    # (S, 1) columns broadcast across actions -> next_states (S, A)
    next_states = np.where(terminal[:, None], states[:, None], next_states)
    # One next-state index per (s, a) -> one-hot vector over next states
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
    """Assign each move's reward to its reachable next states."""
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
    transitions, terminal = _move_transitions(_grid_next_states(rows, cols), [0, -1])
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


def slippery_random_walk(num_nonterminal: int, slip_probability: float) -> TabularMDP:
    """Return a TabularMDP with slips opposite to the chosen action.

    From an interior state, reverse the chosen direction with probability
    slip_probability. Left slips right and right slips left. Otherwise,
    move as chosen.
    """
    walk = random_walk(num_nonterminal)  # S = num_nonterminal + 2
    # walk.P (S, 2, S) [state, action, next state], actions left and right
    # reversed_moves[s, a, n] = walk.P[s, 1 - a, n]
    reversed_moves = walk.P[:, ::-1, :]
    # Chosen move with weight 1 - p, opposite move with p = slip_probability
    transitions = (1 - slip_probability) * walk.P + slip_probability * reversed_moves
    rewards = np.zeros_like(transitions)  # (S, 2, S)
    # [-2, :, -1] [state before right terminal, either action, right terminal]
    rewards[-2, :, -1] = 1.0
    return TabularMDP(transitions, rewards, walk.terminal, walk.start_state)


def cliff_walking(rows: int = 4, cols: int = 12) -> TabularMDP:
    """Cliff contact costs -100 and resets to start without terminating."""
    start, goal = (rows - 1) * cols, rows * cols - 1
    targets = _grid_next_states(rows, cols)
    falls = (start < targets) & (targets < goal)  # bottom-row cliff cells
    next_states = np.where(falls, start, targets)
    transitions, terminal = _move_transitions(next_states, [goal])
    move_rewards = np.where(falls, -100.0, -1.0)
    return _from_expected_rewards(transitions, move_rewards, terminal, start)


def dyna_maze() -> TabularMDP:
    """Fixed-start maze. Walls block movement and entering the goal pays +1."""
    layout = (
        ".......#G",
        "..#....#.",
        "S.#....#.",
        "..#......",
        ".....#...",
        ".........",
    )
    board = "".join(layout)
    walls = np.array(list(board)) == "#"
    states = np.arange(len(board))[:, None]
    targets = _grid_next_states(len(layout), len(layout[0]))
    next_states = np.where(walls[states] | walls[targets], states, targets)
    goal = board.index("G")
    transitions, terminal = _move_transitions(next_states, [goal])
    return _from_expected_rewards(
        transitions, next_states == goal, terminal, board.index("S")
    )
