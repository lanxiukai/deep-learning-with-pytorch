"""Train separate AlphaGo-style models and compare small-board PUCT leaf estimates.

A capture-first heuristic generates synthetic move labels for the supervised
policy and the fast rollout policy. A copy of the supervised policy learns by
REINFORCE against a frozen opponent. The improved policy then generates new
self-play games for the value model, which predicts outcomes for the player to
move. The supervised policy provides PUCT priors. Leaf evaluations mix the
independent value prediction with one terminal rollout.

The comparison records root visit distributions from a separately seeded
demonstration game. CSV actions use zero-based row-major indices with pass last.

This example uses small CPU models, a fixed opponent, and all positions in each
value-training game. For the original training and search on full-size Go, see
Silver et al., Nature 529, 484–489 (2016), https://doi.org/10.1038/nature16961.
"""

import argparse
import csv
from functools import partial
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.tree_search.alphago import (
    capture_first_action,
    fit_model,
    improve_policy,
    make_leaf_evaluator,
    make_networks,
    play_game,
    sample_policy_action,
)
from dl_utils.tree_search.go import (
    BLACK,
    DEFAULT_BOARD_SIZE,
    DEFAULT_KOMI,
    MAX_BOARD_SIZE,
    MIN_BOARD_SIZE,
    WHITE,
    GoState,
)
from dl_utils.tree_search.go_search import SearchNode, run_search

OUTPUT_DIR = infer_project_root() / "output/rl/search_and_self_play/alphago"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare AlphaGo-style leaf estimates on small-board Go."
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=range(MIN_BOARD_SIZE, MAX_BOARD_SIZE + 1),
        default=DEFAULT_BOARD_SIZE,
    )
    parser.add_argument(
        "--komi", type=float, default=DEFAULT_KOMI, help="Points awarded to White."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy-games", type=int, default=20)
    parser.add_argument("--rl-games", type=int, default=12)
    parser.add_argument("--value-games", type=int, default=20)
    parser.add_argument(
        "--epochs", type=int, default=4, help="Epochs for each supervised fit."
    )
    parser.add_argument(
        "--simulations", type=int, default=32, help="PUCT simulations per variant."
    )
    parser.add_argument(
        "--rollout-weight",
        type=float,
        default=0.5,
        help="Compare this weight with 0 and 1.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    if min(args.policy_games, args.rl_games, args.value_games, args.epochs) < 1:
        parser.error("Game counts and epochs must be positive.")
    if args.simulations < 0 or not 0 <= args.rollout_weight <= 1:
        parser.error(
            "Simulations must be nonnegative and rollout weight must lie in [0, 1]."
        )
    if not 0 <= args.seed < 2**64 or not isfinite(args.komi):
        parser.error(
            "Seed must be a nonnegative 64-bit integer and komi must be finite."
        )
    return args


def save_comparison(
    output: Path, state: GoState, searches: dict[float, SearchNode]
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    probabilities = {weight: root.visit_policy() for weight, root in searches.items()}
    legal = set(state.legal_actions())
    with (output / "root_policy.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "rollout_weight",
                "action",
                "row",
                "column",
                "stone",
                "legal",
                "prior",
                "visits",
                "probability",
                "mean_value",
                "selected",
            )
        )
        for weight, root in searches.items():
            distribution = probabilities[weight]
            selected = int(distribution.argmax())
            for action, count in enumerate(root.visit_counts):
                is_pass = action == state.pass_action
                row, column = ("", "") if is_pass else divmod(action, state.size)
                writer.writerow(
                    (
                        weight,
                        action,
                        row,
                        column,
                        "" if is_pass else state.board[action],
                        int(action in legal),
                        root.priors[action],
                        count,
                        distribution[action],
                        root.value_sums[action] / count if count else "",
                        int(action == selected),
                    )
                )

    from matplotlib.patches import Rectangle

    from dl_utils.plot._backend import pyplot as plt

    board = np.asarray(state.board).reshape(state.size, state.size)
    peak = max(float(distribution.max()) for distribution in probabilities.values())
    fig, axes = plt.subplots(
        1, len(searches), figsize=(3.2 * len(searches) + 1, 3.8), layout="constrained"
    )
    player = "Black" if state.to_play == BLACK else "White"
    fig.suptitle(
        f"{player} to play after {state.move_number} moves · selected placement outlined"
    )
    for ax, (weight, distribution) in zip(axes, probabilities.items()):
        points = distribution[: state.pass_action].reshape(board.shape)
        ax.imshow(points, cmap="Blues", vmin=0, vmax=peak)
        for stone, color, edge in (
            (BLACK, "black", "white"),
            (WHITE, "white", "black"),
        ):
            rows, columns = np.where(board == stone)
            ax.scatter(columns, rows, s=420 / state.size, color=color, edgecolors=edge)
        selected = int(distribution.argmax())
        pass_chosen = " (selected)" if selected == state.pass_action else ""
        if selected != state.pass_action:
            row, column = divmod(selected, state.size)
            outline = Rectangle(
                (column - 0.5, row - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#e58606",
                linewidth=2,
            )
            ax.add_patch(outline)
        ax.set(
            xticks=range(state.size),
            yticks=range(state.size),
            xlabel="Column",
            title=f"Rollout weight {weight:g}\nPass {distribution[-1]:.1%}{pass_chosen}",
        )
    axes[0].set_ylabel("Row")
    has_visits = any(root.visit_counts.any() for root in searches.values())
    label = "Share of root visits" if has_visits else "Legal policy prior"
    fig.colorbar(axes[0].images[0], ax=axes, label=label, shrink=0.85)
    fig.savefig(output / "root_policy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    demo_seed, rl_seed, value_seed, position_seed, search_seed = np.random.SeedSequence(
        args.seed
    ).spawn(5)
    start = GoState.new(size=args.size, komi=args.komi)
    policy, rollout, value = make_networks(args.size)

    teacher = partial(capture_first_action, rng=np.random.default_rng(demo_seed))
    positions, actions = [], []
    for _ in range(args.policy_games):
        moves, _ = play_game(start, teacher)
        positions.extend(state.encode() for state, _ in moves)
        actions.extend(action for _, action in moves)
    inputs, targets = np.stack(positions), np.asarray(actions, dtype=np.int64)
    policy_loss = fit_model(policy, inputs, targets, F.cross_entropy, args.epochs)
    rollout_loss = fit_model(rollout, inputs, targets, F.cross_entropy, args.epochs)

    improved, rl_results = improve_policy(
        start, policy, args.rl_games, np.random.default_rng(rl_seed)
    )
    choose = partial(
        sample_policy_action, policy=improved, rng=np.random.default_rng(value_seed)
    )
    positions, outcomes = [], []
    for _ in range(args.value_games):
        moves, terminal = play_game(start, choose)
        result = terminal.outcome()
        positions.extend(state.encode() for state, _ in moves)
        outcomes.extend(state.to_play * result for state, _ in moves)
    targets = np.asarray(outcomes, dtype=np.float32)[:, None]
    value_loss = fit_model(value, np.stack(positions), targets, F.mse_loss, args.epochs)

    teacher = partial(capture_first_action, rng=np.random.default_rng(position_seed))
    moves, _ = play_game(start, teacher)
    position, _ = moves[min(2 * args.size, len(moves) - 1)]
    searches = {}
    for weight in sorted({0.0, args.rollout_weight, 1.0}):
        evaluate = make_leaf_evaluator(
            policy, value, rollout, np.random.default_rng(search_seed), weight
        )
        searches[weight] = run_search(position, evaluate, args.simulations)
    save_comparison(args.output_dir, position, searches)

    print(
        f"Policy and rollout cross-entropies were {policy_loss:.3f} and {rollout_loss:.3f} on {len(actions)} heuristic moves"
    )
    print(
        f"The policy-gradient learner won {rl_results.count(1)}/{args.rl_games} training games against the fixed policy"
    )
    print(
        f"Value mean squared error was {value_loss:.3f} on {len(outcomes)} self-play positions"
    )
    for weight, root in searches.items():
        action = int(root.visit_policy().argmax())
        move = (
            "pass" if action == position.pass_action else str(divmod(action, args.size))
        )
        print(
            f"Rollout weight {weight:g} selected {move} with {root.visit_counts[action]} visits"
        )
    print(args.output_dir)
    return args.output_dir


if __name__ == "__main__":
    main()
