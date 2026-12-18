"""Policy-value learning from search-guided games of small-board Go."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F

from dl_utils.tree_search.go import BLACK, INPUT_PLANES, WHITE, GoState
from dl_utils.tree_search.go_search import Evaluator, SearchNode, run_search


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.relu(features + self.residual(features))


class AlphaGoZeroNet(nn.Module):
    """Predict action logits and the expected outcome for the player to move."""

    def __init__(self, size: int, channels: int = 16, residual_blocks: int = 2):
        super().__init__()
        points = size * size
        self.trunk = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            *(ResidualBlock(channels) for _ in range(residual_blocks)),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * points, points + 1),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(points, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(planes)
        return self.policy_head(features), self.value_head(features).squeeze(-1)


def frozen_copy(network: AlphaGoZeroNet) -> AlphaGoZeroNet:
    """Snapshot weights and batch-normalization statistics for search."""
    return deepcopy(network).eval().requires_grad_(False)


def _network_evaluator(network: AlphaGoZeroNet) -> Evaluator:
    network.eval()
    device = next(network.parameters()).device

    def evaluate(state: GoState) -> tuple[NDArray[np.float32], float]:
        planes = torch.from_numpy(state.encode()).unsqueeze(0).to(device)
        logits, value = network(planes)
        return logits[0].cpu().numpy(), value.item()

    return evaluate


@dataclass(frozen=True, slots=True)
class TrainingExample:
    planes: NDArray[np.float32]
    policy: NDArray[np.float32]
    value: float


@torch.inference_mode()
def play_self_game(
    state: GoState,
    best: AlphaGoZeroNet,
    rng: np.random.Generator,
    *,
    simulations: int,
    temperature_moves: int,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    noise_fraction: float = 0.25,
) -> list[TrainingExample]:
    """Use the fixed best network on both sides and label the finished game."""
    if simulations < 1:
        raise ValueError("Self-play requires at least one simulation per move.")
    evaluate = _network_evaluator(best)
    root = None
    trajectory = []
    while not state.is_terminal:
        root = run_search(
            state,
            evaluate,
            simulations,
            c_puct=c_puct,
            rng=rng,
            dirichlet_alpha=dirichlet_alpha,
            noise_fraction=noise_fraction,
            root=root,
        )
        sample_move = state.move_number < temperature_moves
        policy = root.visit_policy(temperature=1.0 if sample_move else 0.0)
        action = int(
            rng.choice(policy.size, p=policy) if sample_move else policy.argmax()
        )
        trajectory.append((state.encode(), policy.astype(np.float32), state.to_play))
        root = root.children[action]
        state = root.state

    black_outcome = state.outcome()
    return [
        TrainingExample(planes, policy, float(player * black_outcome))
        for planes, policy, player in trajectory
    ]


@dataclass(frozen=True, slots=True)
class TrainingLosses:
    policy_loss: float
    value_loss: float
    l2_loss: float


def train_candidate(
    candidate: AlphaGoZeroNet,
    optimizer: torch.optim.Optimizer,
    replay: Iterable[TrainingExample],
    rng: np.random.Generator,
    *,
    steps: int,
    batch_size: int,
    l2: float,
) -> TrainingLosses:
    """Take SGD steps using minibatches drawn uniformly from replay."""
    examples = tuple(replay)
    if not examples or steps < 1 or batch_size < 1:
        raise ValueError("Training requires replay examples, steps and a batch size.")
    candidate.train()
    device = next(candidate.parameters()).device
    losses = np.zeros(3)
    for _ in range(steps):
        batch = [examples[i] for i in rng.integers(len(examples), size=batch_size)]
        planes = torch.from_numpy(np.stack([sample.planes for sample in batch])).to(
            device
        )
        policy = torch.from_numpy(np.stack([sample.policy for sample in batch])).to(
            device
        )
        values = torch.tensor(
            [sample.value for sample in batch], dtype=torch.float32, device=device
        )

        logits, predictions = candidate(planes)
        # Zero target mass on illegal actions still leaves their logits in the softmax.
        policy_loss = -(policy * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        value_loss = F.mse_loss(predictions, values)
        l2_loss = (
            l2 * torch.stack([p.square().sum() for p in candidate.parameters()]).sum()
        )
        optimizer.zero_grad(set_to_none=True)
        (policy_loss + value_loss + l2_loss).backward()
        optimizer.step()
        losses += (policy_loss.item(), value_loss.item(), l2_loss.item())

    return TrainingLosses(*(losses / steps).tolist())


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    wins: int
    losses: int
    draws: int

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.games

    @property
    def promoted(self) -> bool:
        return 100 * self.wins > 55 * self.games


def _play_evaluation_game(
    state: GoState,
    players: dict[int, tuple[Evaluator, int]],
    c_puct: float,
) -> int:
    # Each network retains only the statistics it computed for this game.
    roots: dict[int, SearchNode | None] = {BLACK: None, WHITE: None}
    while not state.is_terminal:
        player = state.to_play
        evaluate, simulations = players[player]
        root = run_search(
            state,
            evaluate,
            simulations,
            c_puct=c_puct,
            noise_fraction=0.0,
            root=roots[player],
        )
        action = int(root.visit_policy(temperature=0.0).argmax())
        child = root.children.get(action)
        other_root = roots[-player]
        roots[player] = child
        roots[-player] = (
            other_root.children.get(action) if other_root is not None else None
        )
        state = child.state if child is not None else state.play(action)
    return state.outcome()


@torch.inference_mode()
def evaluate_match(
    state: GoState,
    first: AlphaGoZeroNet,
    second: AlphaGoZeroNet,
    rng: np.random.Generator,
    *,
    pairs: int,
    simulations: int,
    opponent_simulations: int | None = None,
    c_puct: float = 1.5,
) -> EvaluationResult:
    """Score the first player in paired openings with colors swapped.

    Search uses maximum visits. A zero-simulation player chooses the legal move
    with the highest prior from its policy head.
    """
    if pairs < 1:
        raise ValueError("Evaluation requires at least one pair of games.")
    placements = [a for a in state.legal_actions() if a != state.pass_action]
    if opponent_simulations is None:
        opponent_simulations = simulations
    first_player = (_network_evaluator(first), simulations)
    second_player = (_network_evaluator(second), opponent_simulations)
    order = rng.permutation(placements)
    results = []
    for pair in range(pairs):
        # Share an opening between colors, including positions where only pass is legal.
        opening = state.play(int(order[pair % len(order)])) if len(order) else state
        for color in (BLACK, WHITE):
            players = {color: first_player, -color: second_player}
            outcome = _play_evaluation_game(opening, players, c_puct)
            results.append(color * outcome)
    return EvaluationResult(results.count(1), results.count(-1), results.count(0))
