"""Finite deterministic alternating TicTacToe, with a global +1 outcome."""

from dataclasses import dataclass

import numpy as np

LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


@dataclass(frozen=True)
class TicTacToe:
    board: tuple[int, ...] = (0,) * 9
    player: int = 1

    def __post_init__(self):
        if (
            len(self.board) != 9
            or any(value not in (-1, 0, 1) for value in self.board)
            or self.player not in (-1, 1)
        ):
            raise ValueError("Use nine {-1,0,1} cells and a current player of +/-1.")

    def outcome(self) -> int | None:
        for first, second, third in LINES:
            if (
                self.board[first]
                and self.board[first] == self.board[second] == self.board[third]
            ):
                return self.board[first]
        return 0 if all(self.board) else None

    def legal_mask(self):
        if self.outcome() is not None:
            return np.zeros(9, dtype=bool)
        return np.array([value == 0 for value in self.board], dtype=bool)

    def move(self, action: int):
        if self.outcome() is not None or not 0 <= action < 9 or self.board[action] != 0:
            raise ValueError(
                "A move must fill a legal empty cell of a nonterminal game."
            )
        board = list(self.board)
        board[action] = self.player
        return TicTacToe(tuple(board), -self.player)

    def encode(self):
        """Current-player board plus its identity; contains no future outcome."""
        return np.array(
            [value * self.player for value in self.board] + [self.player],
            dtype=np.float32,
        )
