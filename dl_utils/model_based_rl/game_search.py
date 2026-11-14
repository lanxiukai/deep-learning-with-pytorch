"""Parent-player edge statistics; single-agent discounted backups are unchanged."""

from dataclasses import dataclass, field

import numpy as np

from dl_utils.model_based_rl.game_rules import TicTacToe


@dataclass
class GameNode:
    position: TicTacToe
    children: dict[int, GameNode] = field(default_factory=dict)
    expanded: bool = False

    def __post_init__(self):
        self.legal = self.position.legal_mask()
        self.prior = np.zeros(9)
        self.visits = np.zeros(9, dtype=np.int64)
        self.value_sum = np.zeros(9)

    def expand(self, prior):
        prior = np.asarray(prior, dtype=float)
        if (
            self.expanded
            or not self.legal.any()
            or prior.shape != (9,)
            or not np.isfinite(prior).all()
            or (prior < 0).any()
        ):
            raise ValueError(
                "Expand a fresh nonterminal node with nine finite prior scores."
            )
        self.prior = np.where(self.legal, prior, 0).copy()
        if self.prior.sum() <= 0:
            raise ValueError("Legal prior mass must be positive.")
        self.prior /= self.prior.sum()
        self.expanded = True

    def root_noise(self, rng, *, alpha, fraction):
        """Caller invokes exactly once at the training root; network logits stay untouched."""
        if alpha <= 0 or not 0 <= fraction <= 1:
            raise ValueError(
                "Dirichlet alpha must be positive and mixture fraction in [0,1]."
            )
        legal = np.flatnonzero(self.legal)
        noise = rng.dirichlet(np.full(len(legal), alpha))
        self.prior[legal] = (1 - fraction) * self.prior[legal] + fraction * noise

    def select_puct(self, coefficient):
        # Exact score ties use the first legal index, including the all-zero case.
        if self.visits.sum() == 0:
            return int(np.where(self.legal, self.prior, -np.inf).argmax())
        mean = self.value_sum / np.maximum(self.visits, 1)
        score = mean + coefficient * self.prior * np.sqrt(self.visits.sum()) / (
            1 + self.visits
        )
        return int(np.where(self.legal, score, -np.inf).argmax())

    def select_uct(self, rng, coefficient):
        unvisited = np.flatnonzero(self.legal & (self.visits == 0))
        if len(unvisited):
            return int(rng.choice(unvisited))
        score = self.value_sum / np.maximum(self.visits, 1) + coefficient * np.sqrt(
            np.log(self.visits.sum()) / np.maximum(self.visits, 1)
        )
        maximum = np.where(self.legal, score, -np.inf).max()
        return int(rng.choice(np.flatnonzero(self.legal & (score == maximum))))


def backup(path, global_value):
    """Every edge gets the score in its own parent player's perspective."""
    for node, action in reversed(path):
        node.visits[action] += 1
        node.value_sum[action] += node.position.player * global_value


def visit_policy(visits, legal, *, temperature):
    visits, legal = np.asarray(visits), np.asarray(legal)
    if temperature < 0 or visits.shape != legal.shape or visits[legal].sum() <= 0:
        raise ValueError(
            "A nonnegative temperature and visited legal root are required."
        )
    if temperature == 0:
        tied = legal & (visits == visits[legal].max())
        return tied / tied.sum()
    positive = legal & (visits > 0)
    logarithms = np.log(visits[positive]) / temperature
    weights = np.zeros_like(visits, dtype=float)
    weights[positive] = np.exp(logarithms - logarithms.max())
    return weights / weights.sum()
