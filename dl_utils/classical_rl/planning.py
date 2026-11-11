"""Deterministic models, predecessor bookkeeping, and maze task primitives."""

import heapq
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP


class DeterministicModel:
    """Last observed transition; appropriate only for deterministic dynamics.

    Dyna-Q+ may explicitly initialize untried actions of an observed state to
    zero-reward nonterminal self loops. Only real observations change last_tried.
    """

    def __init__(self, num_states: int, num_actions: int):
        self.next_states = np.full((num_states, num_actions), -1, dtype=int)
        self.rewards = np.zeros((num_states, num_actions))
        self.terminated = np.zeros((num_states, num_actions), dtype=bool)
        self.last_tried = np.zeros((num_states, num_actions), dtype=int)
        self.real_observed = np.zeros((num_states, num_actions), dtype=bool)
        self.predecessors: dict[int, set[tuple[int, int]]] = {}
        self._pairs: list[tuple[int, int]] = []

    def _store(
        self, state: int, action: int, next_state: int, reward: float, terminated: bool
    ):
        old_next = int(self.next_states[state, action])
        pair = (state, action)
        if old_next >= 0:
            self.predecessors[old_next].discard(pair)
        else:
            self._pairs.append(pair)
        self.next_states[state, action] = next_state
        self.rewards[state, action] = reward
        self.terminated[state, action] = terminated
        self.predecessors.setdefault(next_state, set()).add(pair)

    def observe(
        self,
        state: int,
        action: int,
        next_state: int,
        reward: float,
        terminated: bool,
        *,
        real_step: int,
        include_untried: bool = False,
    ) -> None:
        if include_untried:
            for candidate in range(self.next_states.shape[1]):
                if self.next_states[state, candidate] < 0:
                    self._store(state, candidate, state, 0.0, False)
        self._store(state, action, next_state, reward, terminated)
        self.real_observed[state, action] = True
        self.last_tried[state, action] = real_step

    def sample_pair(self, rng: np.random.Generator) -> tuple[int, int]:
        return self._pairs[int(rng.integers(len(self._pairs)))]

    def transition(self, state: int, action: int) -> tuple[int, float, bool]:
        next_state = int(self.next_states[state, action])
        if next_state < 0:
            raise ValueError("The requested state-action pair has no model.")
        return (
            next_state,
            float(self.rewards[state, action]),
            bool(self.terminated[state, action]),
        )

    def exploration_bonus(
        self, state: int, action: int, *, real_step: int, kappa: float
    ) -> float:
        """Elapsed time is measured solely in real environment interactions."""
        return float(kappa * np.sqrt(real_step - self.last_tried[state, action]))


@dataclass
class PriorityQueue:
    """One active priority per pair; stale heap entries are discarded on pop."""

    threshold: float
    _heap: list = field(default_factory=list)
    _active: dict = field(default_factory=dict)
    _version: int = 0
    stale_pops: int = 0

    def push(self, pair: tuple[int, int], priority: float) -> None:
        self._version += 1
        if priority <= self.threshold:
            self._active.pop(pair, None)
            return
        self._active[pair] = self._version
        heapq.heappush(self._heap, (-priority, self._version, pair))

    def pop(self) -> tuple[int, int] | None:
        while self._heap:
            _, version, pair = heapq.heappop(self._heap)
            if self._active.get(pair) != version:
                self.stale_pops += 1
                continue
            del self._active[pair]
            return pair
        return None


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
    else:
        raise ValueError("layout must be stationary, shortcut, or blocking.")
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


def model_state(model: DeterministicModel) -> dict[str, NDArray]:
    """Arrays sufficient to reconstruct the learned model and predecessor map."""
    return {
        "next_states": model.next_states,
        "model_rewards": model.rewards,
        "model_terminated": model.terminated,
        "last_tried": model.last_tried,
        "real_observed": model.real_observed,
    }
