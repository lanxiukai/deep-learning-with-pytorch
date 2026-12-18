"""Small-board policy training and leaf evaluation in the AlphaGo style."""

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from dl_utils.tree_search.go import BLACK, INPUT_PLANES, WHITE, GoState
from dl_utils.tree_search.go_search import Evaluator, legal_policy


class RolloutPolicy(nn.Module):
    """Score placements with one local filter over the current board planes."""

    def __init__(self) -> None:
        super().__init__()
        self.placements = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.pass_logit = nn.Parameter(torch.zeros(1))

    def forward(self, positions: Tensor) -> Tensor:
        placements = self.placements(positions[:, :2]).flatten(1)
        passes = self.pass_logit.expand(len(positions), 1)
        return torch.cat((placements, passes), dim=1)


def make_networks(size: int) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Create independent policy, rollout, and value models for CPU use."""

    channels = 16

    def features() -> list[nn.Module]:
        return [
            nn.Conv2d(INPUT_PLANES, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        ]

    inputs = channels * size**2
    policy = nn.Sequential(*features(), nn.Linear(inputs, size**2 + 1))
    value = nn.Sequential(*features(), nn.Linear(inputs, 1), nn.Tanh())
    return policy, RolloutPolicy(), value


def capture_first_action(state: GoState, rng: np.random.Generator) -> int:
    """Prefer immediate captures, break ties randomly, and allow occasional passes."""
    placements = state.legal_actions()[:-1]
    if not placements:
        return state.pass_action
    opponent = -state.to_play
    remaining = [state.play(action).board.count(opponent) for action in placements]
    fewest = min(remaining)
    if fewest == state.board.count(opponent) and rng.random() < 0.05:
        return state.pass_action
    choices = [
        action for action, count in zip(placements, remaining) if count == fewest
    ]
    return int(rng.choice(choices))


def play_game(
    state: GoState, choose: Callable[[GoState], int]
) -> tuple[list[tuple[GoState, int]], GoState]:
    """Record the states before each move along with the final rule state."""
    moves = []
    while not state.is_terminal:
        action = choose(state)
        moves.append((state, action))
        state = state.play(action)
    return moves, state


@torch.no_grad()
def sample_policy_action(
    state: GoState, policy: nn.Module, rng: np.random.Generator
) -> int:
    """Sample the legal softmax of a fixed policy in evaluation mode."""
    position = torch.from_numpy(state.encode())[None]
    probabilities = legal_policy(policy(position)[0].numpy(), state.legal_actions())
    return int(rng.choice(len(probabilities), p=probabilities))


def fit_model(
    model: nn.Module,
    positions: NDArray[np.float32],
    targets: NDArray,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    epochs: int,
) -> float:
    """Fit one model with minibatches and return the last epoch's mean loss."""
    if epochs < 1 or len(positions) == 0:
        raise ValueError("Fitting requires positions and at least one epoch.")
    inputs = torch.from_numpy(positions)
    labels = torch.from_numpy(targets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    total_loss = 0.0
    for _ in range(epochs):
        total_loss = 0.0
        for indices in torch.randperm(len(inputs)).split(64):
            optimizer.zero_grad()
            loss = loss_fn(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
    return total_loss / len(inputs)


def improve_policy(
    state: GoState, policy: nn.Module, games: int, rng: np.random.Generator
) -> tuple[nn.Module, list[int]]:
    """Apply REINFORCE to a policy copy against the fixed supervised policy."""
    policy.eval()
    learner = deepcopy(policy)
    optimizer = torch.optim.Adam(learner.parameters(), lr=1e-3)
    results = []
    for game in range(games):
        side = BLACK if game % 2 == 0 else WHITE
        learner.eval()

        def choose(position: GoState, learner_side: int = side) -> int:
            actor = learner if position.to_play == learner_side else policy
            return sample_policy_action(position, actor, rng)

        moves, terminal = play_game(state, choose)
        result = side * terminal.outcome()
        results.append(result)
        if result == 0:
            continue

        turns = [
            (position, action) for position, action in moves if position.to_play == side
        ]
        if not turns:
            continue
        inputs = torch.from_numpy(
            np.stack([position.encode() for position, _ in turns])
        )
        targets = torch.tensor([action for _, action in turns])
        legal = torch.zeros((len(turns), state.pass_action + 1), dtype=torch.bool)
        for row, (position, _) in enumerate(turns):
            legal[row, list(position.legal_actions())] = True

        learner.train()
        optimizer.zero_grad()
        logits = learner(inputs).masked_fill(~legal, -torch.inf)
        # The terminal return weights the sum of the learner's move log-probabilities.
        loss = result * F.cross_entropy(logits, targets, reduction="sum")
        loss.backward()
        optimizer.step()

    return learner.eval(), results


def rollout_outcome(
    state: GoState, policy: nn.Module, rng: np.random.Generator
) -> float:
    """Roll out to the actual rule endpoint and score it for the leaf player."""
    player = state.to_play
    while not state.is_terminal:
        state = state.play(sample_policy_action(state, policy, rng))
    return float(player * state.outcome())


def make_leaf_evaluator(
    policy: nn.Module,
    value: nn.Module,
    rollout: nn.Module,
    rng: np.random.Generator,
    rollout_weight: float,
) -> Evaluator:
    """Use supervised priors and mix two estimates of the current player's result."""
    if not 0 <= rollout_weight <= 1:
        raise ValueError("Rollout weight must lie in [0, 1].")
    policy.eval()
    value.eval()
    rollout.eval()

    @torch.no_grad()
    def evaluate(state: GoState) -> tuple[NDArray, float]:
        inputs = torch.from_numpy(state.encode())[None]
        logits = policy(inputs)[0].numpy()
        if rollout_weight == 1:
            return logits, rollout_outcome(state, rollout, rng)
        estimate = value(inputs).item()
        if rollout_weight == 0:
            return logits, estimate
        outcome = rollout_outcome(state, rollout, rng)
        return logits, (1 - rollout_weight) * estimate + rollout_weight * outcome

    return evaluate
