"""Small-board Go with positional superko, area scoring, and history planes."""

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

BLACK = 1
WHITE = -1
EMPTY = 0
DEFAULT_BOARD_SIZE = 5
MIN_BOARD_SIZE = 2
MAX_BOARD_SIZE = 9
DEFAULT_KOMI = 2.5
HISTORY_LENGTH = 8
INPUT_PLANES = 2 * HISTORY_LENGTH + 1

type _Board = tuple[int, ...]
type _Neighbors = tuple[tuple[int, ...], ...]


class _LegalMoves(NamedTuple):
    actions: tuple[int, ...]
    captures_by_action: tuple[tuple[int, ...] | None, ...]


@lru_cache(maxsize=MAX_BOARD_SIZE - MIN_BOARD_SIZE + 1)
def _neighbors(size: int) -> _Neighbors:
    neighbors = []
    for point in range(size * size):
        row, column = divmod(point, size)
        adjacent = []
        if row > 0:
            adjacent.append(point - size)
        if row + 1 < size:
            adjacent.append(point + size)
        if column > 0:
            adjacent.append(point - 1)
        if column + 1 < size:
            adjacent.append(point + 1)
        neighbors.append(tuple(adjacent))
    return tuple(neighbors)


def _region(
    board: _Board, neighbors: _Neighbors, start: int
) -> tuple[set[int], set[int]]:
    """Find connected points of the same color and the points on their boundary."""
    color = board[start]
    points = {start}
    boundary = set()
    pending = [start]
    while pending:
        for adjacent in neighbors[pending.pop()]:
            if board[adjacent] != color:
                boundary.add(adjacent)
            elif adjacent not in points:
                points.add(adjacent)
                pending.append(adjacent)
    return points, boundary


def _stone_groups(
    board: _Board, neighbors: _Neighbors
) -> list[tuple[set[int], int] | None]:
    groups: list[tuple[set[int], int] | None] = [None] * len(board)
    for point, color in enumerate(board):
        if color == EMPTY or groups[point] is not None:
            continue
        stones, boundary = _region(board, neighbors, point)
        group = (stones, sum(board[adjacent] == EMPTY for adjacent in boundary))
        for stone in stones:
            groups[stone] = group
    return groups


def _place(board: _Board, action: int, color: int, captures: tuple[int, ...]) -> _Board:
    next_board = list(board)
    next_board[action] = color
    for point in captures:
        next_board[point] = EMPTY
    return tuple(next_board)


@dataclass(frozen=True)
class GoState:
    """A position and its game history. Start a game with :meth:`new`.

    The flat board stores +1 for Black, -1 for White, and 0 for empty. Placement
    actions use zero-based row-major indices. The action after the last point
    is a pass. A placement must leave the new stone's group with a liberty
    after captures and produce a board unseen earlier in the game. Passes may
    repeat a board. Every action advances the move count and changes the player
    to move. Two consecutive passes or the move limit end the game.
    Scoring counts the stones on the final board and empty regions bounded by
    a single color. White receives komi.
    """

    size: int
    komi: float
    max_moves: int
    to_play: int
    move_number: int
    consecutive_passes: int
    board: _Board
    _history: tuple[_Board, ...] = field(repr=False)
    _seen_boards: frozenset[_Board] = field(repr=False)

    @classmethod
    def new(
        cls,
        size: int = DEFAULT_BOARD_SIZE,
        komi: float = DEFAULT_KOMI,
        max_moves: int | None = None,
    ) -> GoState:
        """Start with an empty board and Black to play.

        The default teaching move limit is twice the number of intersections.
        """
        if (
            isinstance(size, bool)
            or not isinstance(size, Integral)
            or not MIN_BOARD_SIZE <= size <= MAX_BOARD_SIZE
        ):
            raise ValueError(
                f"size must be an integer from {MIN_BOARD_SIZE} to {MAX_BOARD_SIZE}"
            )
        if not isfinite(komi):
            raise ValueError("komi must be finite")
        size = int(size)
        if max_moves is None:
            max_moves = 2 * size * size
        if (
            isinstance(max_moves, bool)
            or not isinstance(max_moves, Integral)
            or max_moves < 1
        ):
            raise ValueError("max_moves must be a positive integer")
        board = (EMPTY,) * (size * size)
        return cls(
            size=size,
            komi=float(komi),
            max_moves=int(max_moves),
            to_play=BLACK,
            move_number=0,
            consecutive_passes=0,
            board=board,
            _history=(board,),
            _seen_boards=frozenset((board,)),
        )

    @property
    def pass_action(self) -> int:
        return self.size * self.size

    @property
    def is_terminal(self) -> bool:
        return self.consecutive_passes >= 2 or self.move_number >= self.max_moves

    @cached_property
    def _legal(self) -> _LegalMoves:
        neighbors = _neighbors(self.size)
        groups = _stone_groups(self.board, neighbors)
        actions = []
        captures_by_action: list[tuple[int, ...] | None] = [None] * self.pass_action
        for action, color in enumerate(self.board):
            if color != EMPTY:
                continue
            captures = set()
            has_liberty = False
            for adjacent in neighbors[action]:
                group = groups[adjacent]
                if group is None:
                    has_liberty = True
                else:
                    stones, liberties = group
                    if self.board[adjacent] == self.to_play:
                        # The new stone fills one of this friendly group's liberties.
                        has_liberty |= liberties > 1
                    elif liberties == 1:
                        captures.update(stones)
            # A capture also opens a liberty next to the new stone.
            if not has_liberty and not captures:
                continue
            captured = tuple(captures)
            if _place(self.board, action, self.to_play, captured) in self._seen_boards:
                continue
            actions.append(action)
            captures_by_action[action] = captured
        actions.append(self.pass_action)
        return _LegalMoves(tuple(actions), tuple(captures_by_action))

    def legal_actions(self) -> tuple[int, ...]:
        """Return legal placements in ascending order, followed by pass if active."""
        return () if self.is_terminal else self._legal.actions

    def play(self, action: int) -> GoState:
        """Apply an action and return the next state. Illegal moves raise ValueError."""
        if self.is_terminal:
            raise ValueError("the game has ended")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer")
        action = int(action)
        if action == self.pass_action:
            board = self.board
            seen_boards = self._seen_boards
            passes = self.consecutive_passes + 1
        else:
            if not 0 <= action < self.pass_action:
                raise ValueError("action is outside the board")
            captures = self._legal.captures_by_action[action]
            if captures is None:
                raise ValueError(f"illegal Go action {action}")
            board = _place(self.board, action, self.to_play, captures)
            seen_boards = self._seen_boards | {board}
            passes = 0
        return GoState(
            size=self.size,
            komi=self.komi,
            max_moves=self.max_moves,
            to_play=-self.to_play,
            move_number=self.move_number + 1,
            consecutive_passes=passes,
            board=board,
            _history=(board,) + self._history[: HISTORY_LENGTH - 1],
            _seen_boards=seen_boards,
        )

    def outcome(self) -> int:
        """Return the terminal result from Black's perspective as -1, 0, or +1."""
        if not self.is_terminal:
            raise ValueError("the game is still active")
        area_difference = sum(self.board)
        neighbors = _neighbors(self.size)
        scored = set()
        for point, color in enumerate(self.board):
            if color == EMPTY and point not in scored:
                region, boundary = _region(self.board, neighbors, point)
                scored.update(region)
                border_colors = {self.board[adjacent] for adjacent in boundary}
                if len(border_colors) == 1:
                    area_difference += len(region) * border_colors.pop()
        score = area_difference - self.komi
        return (score > 0) - (score < 0)

    def encode(self) -> NDArray[np.float32]:
        """Encode eight board snapshots followed by a Black-to-play plane.

        Each snapshot contributes the current player's stone plane followed by
        the opponent's. The newest board comes first. Missing snapshots are zero.
        """
        planes = np.zeros((INPUT_PLANES, self.size, self.size), dtype=np.float32)
        history = np.asarray(self._history, dtype=np.int8).reshape(
            -1, self.size, self.size
        )
        end = 2 * len(self._history)
        planes[0:end:2] = history == self.to_play
        planes[1:end:2] = history == -self.to_play
        planes[-1].fill(self.to_play == BLACK)
        return planes
