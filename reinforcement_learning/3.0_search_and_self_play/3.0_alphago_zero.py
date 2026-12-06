"""Train a small AlphaGo Zero policy-value network on CPU.

Run from the project root with
    uv run --locked --no-sync python reinforcement_learning/3.0_search_and_self_play/3.0_alphago_zero.py

The initial best network has random weights. Both sides of a self-play game
search with the frozen best network and add Dirichlet noise at each root. The
chosen action's subtree carries forward. Early moves sample the root visit
distribution. Late moves choose the most visited action and store a one-hot
target. Replay supplies minibatches to a continuously trained candidate. The
frozen candidate replaces the current best only if it wins strictly more than
55% of all evaluation games.

Each evaluation pair starts with the same seeded black placement and swaps
the networks' colors. Both sides search with the same budget and no root noise.
The final match compares the best network with search against its own greedy
policy head. The two CSV files record the iteration metrics and final match.
The board, network, and game budgets are scaled for a short CPU experiment.

Based on Silver et al., Mastering the game of Go without human knowledge
(2017), https://doi.org/10.1038/nature24270.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.history import save_metrics_csv
from dl_utils.tree_search.alphago_zero import (
    AlphaGoZeroNet,
    TrainingExample,
    evaluate_match,
    frozen_copy,
    play_self_game,
    train_candidate,
)
from dl_utils.tree_search.go import (
    DEFAULT_BOARD_SIZE,
    MAX_BOARD_SIZE,
    MIN_BOARD_SIZE,
    GoState,
)

OUTPUT_DIR = infer_project_root() / "output/rl/search_and_self_play/alphago_zero"
SEED = 42
ITERATIONS = 4
SELF_PLAY_GAMES = 4
SIMULATIONS = 12
TEMPERATURE_MOVES = 8
EVALUATION_PAIRS = 4
REPLAY_CAPACITY = 256
TRAIN_STEPS = 24
BATCH_SIZE = 32
LEARNING_RATE = 0.03
MOMENTUM = 0.9
L2_COEFFICIENT = 1e-4


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--size",
        type=int,
        choices=range(MIN_BOARD_SIZE, MAX_BOARD_SIZE + 1),
        default=DEFAULT_BOARD_SIZE,
        help=f"board width (default {DEFAULT_BOARD_SIZE})",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help=f"random seed (default {SEED})"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="directory for the CSVs"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be in [0, 2**64)")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    self_play_rng = np.random.default_rng([args.seed, 0])
    replay_rng = np.random.default_rng([args.seed, 1])
    evaluation_rng = np.random.default_rng([args.seed, 2])
    comparison_rng = np.random.default_rng([args.seed, 3])
    start = GoState.new(size=args.size)
    candidate = AlphaGoZeroNet(start.size)
    optimizer = torch.optim.SGD(
        candidate.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM
    )
    best = frozen_copy(candidate)
    best_iteration = 0
    replay: deque[TrainingExample] = deque(maxlen=REPLAY_CAPACITY)
    metrics: list[dict[str, float | int]] = []

    for iteration in range(1, ITERATIONS + 1):
        new_positions = 0
        for _ in range(SELF_PLAY_GAMES):
            examples = play_self_game(
                start,
                best,
                self_play_rng,
                simulations=SIMULATIONS,
                temperature_moves=TEMPERATURE_MOVES,
            )
            replay.extend(examples)
            new_positions += len(examples)
        losses = train_candidate(
            candidate,
            optimizer,
            replay,
            replay_rng,
            steps=TRAIN_STEPS,
            batch_size=BATCH_SIZE,
            l2=L2_COEFFICIENT,
        )
        snapshot = frozen_copy(candidate)
        result = evaluate_match(
            start,
            snapshot,
            best,
            evaluation_rng,
            pairs=EVALUATION_PAIRS,
            simulations=SIMULATIONS,
        )
        previous_best_iteration = best_iteration
        if result.promoted:
            best = snapshot
            best_iteration = iteration

        metrics.append(
            {
                "board_size": start.size,
                "seed": args.seed,
                "simulations_per_move": SIMULATIONS,
                "iteration": iteration,
                "previous_best_iteration": previous_best_iteration,
                "self_play_games": SELF_PLAY_GAMES,
                "new_positions": new_positions,
                "replay_positions": len(replay),
                "policy_loss": losses.policy_loss,
                "value_loss": losses.value_loss,
                "l2_loss": losses.l2_loss,
                "candidate_wins": result.wins,
                "candidate_draws": result.draws,
                "candidate_losses": result.losses,
                "candidate_win_rate": result.win_rate,
                "promoted": int(result.promoted),
                "best_iteration": best_iteration,
            }
        )
        print(
            f"Iteration {iteration} | {new_positions} new positions | candidate "
            f"{result.wins}W/{result.draws}D/{result.losses}L ({result.win_rate:.1%}) "
            f"| best iteration {best_iteration}",
            flush=True,
        )

    comparison = evaluate_match(
        start,
        best,
        best,
        comparison_rng,
        pairs=EVALUATION_PAIRS,
        simulations=SIMULATIONS,
        opponent_simulations=0,
    )
    output_dir = args.output_dir
    save_metrics_csv(
        {key: [row[key] for row in metrics] for key in metrics[0]},
        output_dir / "iterations.csv",
    )
    save_metrics_csv(
        {
            "board_size": [start.size],
            "seed": [args.seed],
            "best_iteration": [best_iteration],
            "search_simulations_per_move": [SIMULATIONS],
            "search_wins": [comparison.wins],
            "search_draws": [comparison.draws],
            "search_losses": [comparison.losses],
        },
        output_dir / "search_vs_policy.csv",
    )
    print(
        f"Search vs. greedy policy | {comparison.wins}W/{comparison.draws}D/"
        f"{comparison.losses}L | saved CSVs in {output_dir}"
    )
    return output_dir


if __name__ == "__main__":
    main()
