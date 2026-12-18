"""Single-threaded PUCT search for alternating turns in small-board Go."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt

import numpy as np
from numpy.typing import NDArray

from dl_utils.tree_search.go import GoState

Evaluator = Callable[[GoState], tuple[NDArray, float]]


def legal_policy(
    logits: NDArray, actions: Sequence[int] | NDArray[np.intp]
) -> NDArray[np.float64]:
    """Apply softmax over legal actions and leave every other probability zero."""
    indices = np.asarray(actions, dtype=np.intp)
    legal_logits = np.asarray(logits[indices], dtype=np.float64)
    largest = legal_logits.max()
    if not np.isfinite(largest):
        raise ValueError("Legal logits need a finite maximum and may include -inf.")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(legal_logits - largest)
    probabilities = np.zeros(logits.shape, dtype=np.float64)
    probabilities[indices] = weights / weights.sum()
    return probabilities


@dataclass(eq=False)
class SearchNode:
    """A state and its outgoing edge statistics in fixed action order.

    Each value sum uses the perspective of the player to move in this state.
    Children are created only when their incoming edge is selected.
    """

    state: GoState
    priors: NDArray[np.float64] = field(init=False)
    visit_counts: NDArray[np.int64] = field(init=False)
    value_sums: NDArray[np.float64] = field(init=False)
    children: dict[int, SearchNode] = field(default_factory=dict, init=False)
    _actions: NDArray[np.intp] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        num_actions = self.state.pass_action + 1
        self.priors = np.zeros(num_actions, dtype=np.float64)
        self.visit_counts = np.zeros(num_actions, dtype=np.int64)
        self.value_sums = np.zeros(num_actions, dtype=np.float64)

    def visit_policy(self, temperature: float = 1.0) -> NDArray[np.float64]:
        """Turn root counts into a distribution, falling back to the legal prior.

        Temperature zero chooses the first maximum. A terminal root has no
        action distribution and returns an all-zero vector.
        """
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative.")
        if self._actions is None:
            return np.zeros_like(self.priors)

        total_visits = self.visit_counts.sum()
        weights = self.visit_counts if total_visits else self.priors
        if temperature == 0:
            policy = np.zeros_like(self.priors)
            policy[weights.argmax()] = 1.0
            return policy
        if not total_visits:
            return self.priors.copy()
        if temperature == 1:
            return self.visit_counts / total_visits

        visited = self.visit_counts > 0
        log_counts = np.log(self.visit_counts[visited].astype(np.float64))
        with np.errstate(over="ignore", under="ignore"):
            scaled = np.exp((log_counts - log_counts.max()) / temperature)
        policy = np.zeros_like(self.priors)
        policy[visited] = scaled / scaled.sum()
        return policy

    def _expand(self, evaluate: Evaluator) -> float:
        logits, value = evaluate(self.state)
        logits = np.asarray(logits)
        if logits.shape != self.priors.shape:
            raise ValueError(f"Expected {self.priors.size} action logits.")
        if not -1 <= value <= 1:
            raise ValueError("The evaluator value must lie in [-1, 1].")
        actions = np.asarray(self.state.legal_actions(), dtype=np.intp)
        self.priors = legal_policy(logits, actions)
        self._actions = actions
        return float(value)

    def _select(self, c_puct: float, priors: NDArray[np.float64]) -> int:
        actions = self._actions
        assert actions is not None
        counts = self.visit_counts[actions]
        means = np.divide(
            self.value_sums[actions],
            counts,
            out=np.zeros(len(actions)),
            where=counts > 0,
        )
        bonus = c_puct * priors[actions] * sqrt(counts.sum()) / (1 + counts)
        return int(actions[np.argmax(means + bonus)])


def run_search(
    state: GoState,
    evaluate: Evaluator,
    simulations: int,
    *,
    c_puct: float = 1.5,
    rng: np.random.Generator | None = None,
    dirichlet_alpha: float = 0.03,
    noise_fraction: float = 0.0,
    root: SearchNode | None = None,
) -> SearchNode:
    """Update the tree for one move using a fixed evaluator and simulation budget.

    The evaluator returns full action logits and a value in the current player's
    perspective. Root expansion precedes the simulations so each simulation
    adds one visit to a root edge. If enabled, a single Dirichlet draw changes
    root selection scores during this call. Reused children retain their raw
    priors and statistics. Reuse under the same evaluator and its fixed weights.
    """
    if simulations < 0:
        raise ValueError("Simulations must be nonnegative.")
    if not isfinite(c_puct) or c_puct < 0:
        raise ValueError("c_puct must be finite and nonnegative.")
    if not 0 <= noise_fraction <= 1:
        raise ValueError("Noise fraction must lie in [0, 1].")
    if noise_fraction and (not isfinite(dirichlet_alpha) or dirichlet_alpha <= 0):
        raise ValueError("Dirichlet alpha must be finite and positive.")

    if root is None:
        root = SearchNode(state)
    elif root.state != state:
        raise ValueError("The reused root must represent the same Go state.")
    if state.is_terminal:
        return root
    if root._actions is None:
        root._expand(evaluate)

    root_priors = root.priors
    if simulations and noise_fraction:
        if rng is None:
            rng = np.random.default_rng()
        actions = root._actions
        assert actions is not None
        noise = rng.dirichlet(np.full(len(actions), dirichlet_alpha))
        root_priors = root.priors.copy()
        root_priors[actions] = (1 - noise_fraction) * root.priors[
            actions
        ] + noise_fraction * noise

    for _ in range(simulations):
        node = root
        path = []
        while node._actions is not None:
            priors = root_priors if node is root else node.priors
            action = node._select(c_puct, priors)
            path.append((node, action))
            child = node.children.get(action)
            if child is None:
                child = SearchNode(node.state.play(action))
                node.children[action] = child
            node = child

        if node.state.is_terminal:
            value = node.state.to_play * node.state.outcome()
        else:
            value = node._expand(evaluate)
        for parent, action in reversed(path):
            value = -value
            parent.visit_counts[action] += 1
            parent.value_sums[action] += value

    return root
