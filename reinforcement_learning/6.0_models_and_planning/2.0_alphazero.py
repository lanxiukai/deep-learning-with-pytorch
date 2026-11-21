"""TicTacToe AlphaZero: PUCT self-play, completed-game targets and joint fitting.

Current RL elective: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
7.4c-search-and-self-play.md sections 3-6 and 7.1a-rl-implementation-plan.md
section 3. Known-rule MCTS is established within 7.4c; PPO/SAC is not required.
Teaching choices: width64 MLP, per-round snapshot, fixed32 simulations, fresh
tree per real move, constant PUCT, training-root Dirichlet once and temperature1.
This is neither the paper's concurrent schedule nor an AlphaGo Zero promotion
tournament. No MuZero/learned game model. Frozen-opponent evaluation balances
both seats and compares network-only, network+search and equal-simulation MCTS.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.model_based_rl.alphazero import (
    evaluate_matches,
    search_position,
    train_alphazero_round,
)
from dl_utils.model_based_rl.self_play import (
    PolicyValueNetwork,
    SelfPlayReplay,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/search_self_play/alphazero"
SEEDS = (17, 31)
ROUNDS = 6
RESUME_ROUNDS = 1
GAMES_PER_ROUND = 16
SIMULATIONS = 32
WIDTH = 64
UPDATES_PER_ROUND = 40
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
L2_COEFFICIENT = 1e-4
REPLAY_CAPACITY = 5000
PUCT_COEFFICIENT = 1.5
UCT_COEFFICIENT = 1.4
DIRICHLET_ALPHA = 0.3
ROOT_NOISE_FRACTION = 0.25
TRAIN_TEMPERATURE = 1.0
EVALUATION_GAMES_PER_SEAT = 8


def search(position, network, *, method, rng, training):
    return search_position(
        position,
        network,
        method=method,
        rng=rng,
        training=training,
        simulations=SIMULATIONS,
        dirichlet_alpha=DIRICHLET_ALPHA,
        root_noise_fraction=ROOT_NOISE_FRACTION,
        puct_coefficient=PUCT_COEFFICIENT,
        uct_coefficient=UCT_COEFFICIENT,
    )


def evaluate(network, *, controller, seed):
    return evaluate_matches(
        network,
        controller=controller,
        seed=seed,
        search=search,
        evaluation_games_per_seat=EVALUATION_GAMES_PER_SEAT,
    )


def evaluation_summary(rows):
    """Report win/draw/loss and real decision compute separately for each seat."""
    summaries = []
    for opponent in ("random", "pure_mcts"):
        for seat in (1, -1):
            selected = [
                row
                for row in rows
                if row["opponent"] == opponent and row["seat"] == seat
            ]
            decisions = sum(row["learner_moves"] for row in selected)
            summaries.append(
                {
                    "opponent": opponent,
                    "seat": seat,
                    "games": len(selected),
                    "wins": sum(row["outcome"] == 1 for row in selected),
                    "draws": sum(row["outcome"] == 0 for row in selected),
                    "losses": sum(row["outcome"] == -1 for row in selected),
                    "mean_score": float(np.mean([row["score"] for row in selected])),
                    "mean_cost_per_game": {
                        name: sum(row[f"learner_{name}"] for row in selected)
                        / len(selected)
                        for name in ("simulations", "rule_steps", "network_calls")
                    },
                    "mean_cost_per_learner_move": {
                        name: sum(row[f"learner_{name}"] for row in selected)
                        / decisions
                        for name in ("simulations", "rule_steps", "network_calls")
                    },
                }
            )
    return summaries


def new_objects():
    network = PolicyValueNetwork(WIDTH)
    return (
        {"network": network},
        {"network": torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)},
        SelfPlayReplay(REPLAY_CAPACITY),
    )


def main():
    torch.set_num_threads(1)
    protocol = {
        "theory_source": "ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c",
        "guide": "7.4c-search-and-self-play.md sections 3-6; 7.1a section 3 (Optional)",
        "game": "alternating deterministic TicTacToe, true terminal global+1 outcome, no intermediate reward/discount",
        "encoding": "current-player board9 + player identity1",
        "search": "fresh history tree, fixed PUCT, all-zero visits choose maximum prior with lowest-index tie",
        "root_noise": "one legal Dirichlet draw per training root; no evaluation noise or network mutation",
        "labels": "full visit policy; value=current_player*true_global_terminal_outcome",
        "selection": "last fixed training budget; no best-network tournament",
        "evaluation": "frozen random/pure-MCTS opponents; equal first/second seats; zero-temperature visits use uniform ties",
        "baseline": "pure MCTS shares simulation count; rule transitions and neural calls reported separately",
        "schedule_limit": "small per-round snapshots, no paper-scale/concurrent schedule claim",
        "resume": "completed-game/round boundary; no partial-game continuation",
    }
    config = {
        "seeds": SEEDS,
        "rounds": ROUNDS,
        "resumed_rounds": RESUME_ROUNDS,
        "games_per_round": GAMES_PER_ROUND,
        "simulations_per_search": SIMULATIONS,
        "width": WIDTH,
        "updates_per_round": UPDATES_PER_ROUND,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "l2_coefficient": L2_COEFFICIENT,
        "replay_capacity": REPLAY_CAPACITY,
        "puct_coefficient": PUCT_COEFFICIENT,
        "uct_coefficient": UCT_COEFFICIENT,
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "root_noise_fraction": ROOT_NOISE_FRACTION,
        "train_temperature": TRAIN_TEMPERATURE,
        "evaluation_games_per_seat_per_opponent": EVALUATION_GAMES_PER_SEAT,
        "torch_version": str(torch.__version__),
        "threads": 1,
        "seed_recipe": "Torch init=seed; PCG64 actions/search/replay=seed+100/200/300; evaluation independent seed+50000/60000",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/model_based_rl/alphazero.py"),
        Path("dl_utils/model_based_rl/self_play.py"),
        Path("dl_utils/model_based_rl/game_search.py"),
        Path("dl_utils/model_based_rl/__init__.py"),
        Path("dl_utils/model_based_rl/game_rules.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/targets.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/filesystem/directories.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    write_json(output / "protocol.json", protocol)
    scores, learning, metrics = {}, [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rngs = {
            name: np.random.default_rng(seed + offset)
            for name, offset in (("actions", 100), ("search", 200), ("replay", 300))
        }
        models, optimizers, replay = new_objects()
        network, optimizer = models["network"], optimizers["network"]
        initial = evaluate(network, controller="alphazero", seed=seed + 50000)
        counters = {
            "rounds": 0,
            "games": 0,
            "actual_self_play_moves": 0,
            "updates": 0,
            "simulations": 0,
            "rule_steps": 0,
            "network_calls": 0,
            "root_noise_draws": 0,
        }
        losses, game_records, round_scores = [], [], []
        run_dir = output / f"seed{seed}"
        run_dir.mkdir()
        started, updates_at_restore = perf_counter(), 0
        for round_index in tqdm(
            range(ROUNDS + RESUME_ROUNDS), desc=f"AlphaZero seed={seed}", unit="round"
        ):
            train_alphazero_round(
                network,
                optimizer,
                replay,
                rngs,
                counters,
                game_records,
                losses,
                round_scores,
                round_index,
                search,
                batch_size=BATCH_SIZE,
                games_per_round=GAMES_PER_ROUND,
                l2_coefficient=L2_COEFFICIENT,
                train_temperature=TRAIN_TEMPERATURE,
                updates_per_round=UPDATES_PER_ROUND,
            )
            if counters["rounds"] == ROUNDS:
                save_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="episode",
                    rngs=rngs,
                    replay=replay,
                    extra={
                        "config": config,
                        "protocol": protocol,
                        "losses": losses,
                        "games": game_records,
                        "round_losses": round_scores,
                    },
                )
                models, optimizers, replay = new_objects()
                restored = load_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    boundary="episode",
                    rngs=rngs,
                    replay=replay,
                )
                network, optimizer = models["network"], optimizers["network"]
                counters, extra = restored["counters"], restored["extra"]
                losses, game_records, round_scores = (
                    extra["losses"],
                    extra["games"],
                    extra["round_losses"],
                )
                updates_at_restore = counters["updates"]
        save_checkpoint(
            run_dir / "final.pth",
            models=models,
            optimizers=optimizers,
            counters=counters,
            boundary="episode",
            rngs=rngs,
            replay=replay,
            extra={
                "config": config,
                "protocol": protocol,
                "losses": losses,
                "games": game_records,
                "round_losses": round_scores,
            },
        )
        models, optimizers, loaded_replay = new_objects()
        load_checkpoint(
            run_dir / "final.pth",
            models=models,
            optimizers=optimizers,
            boundary="episode",
            rngs=rngs,
            replay=loaded_replay,
        )
        training_seconds = perf_counter() - started
        evaluations = {
            controller: evaluate(
                models["network"], controller=controller, seed=seed + 60000
            )
            for controller in ("alphazero", "network_only", "pure_mcts")
        }
        for controller, rows in evaluations.items():
            for opponent in ("random", "pure_mcts"):
                scores.setdefault(f"{controller} vs {opponent}", []).append(
                    [
                        float(
                            np.mean(
                                [
                                    row["score"]
                                    for row in rows
                                    if row["opponent"] == opponent
                                ]
                            )
                        )
                    ]
                )
        write_json(run_dir / "self_play_games.json", game_records)
        write_json(run_dir / "losses.json", losses)
        write_json(
            run_dir / "evaluations.json",
            {
                "initial_alphazero": initial,
                "loaded_final": evaluations,
                "summary": {
                    "initial_alphazero": evaluation_summary(initial),
                    "loaded_final": {
                        controller: evaluation_summary(rows)
                        for controller, rows in evaluations.items()
                    },
                },
            },
        )
        metrics.append(
            {
                "seed": seed,
                **counters,
                "replay_positions": len(loaded_replay),
                "resumed_updates": counters["updates"] - updates_at_restore,
                "training_seconds": training_seconds,
                "initial_score": float(np.mean([row["score"] for row in initial])),
                "loaded_scores": {
                    name: float(np.mean([row["score"] for row in rows]))
                    for name, rows in evaluations.items()
                },
                "evaluation_actual_moves": sum(row["actual_moves"] for row in initial)
                + sum(
                    row["actual_moves"] for rows in evaluations.values() for row in rows
                ),
            }
        )
        learning.append(round_scores)
    write_json(output / "run_metrics.json", metrics)
    save_report(
        output,
        {name: np.asarray(values) for name, values in scores.items()},
        steps=np.array([(ROUNDS + RESUME_ROUNDS) * GAMES_PER_ROUND]),
        xlabel="Completed self-play games before frozen evaluation",
        ylabel="Win + half draw rate, balanced seats",
        title="TicTacToe AlphaZero and equal-simulation search baselines",
        metadata=protocol,
        name="frozen_scores",
    )
    save_report(
        output,
        {"policy/value objective": np.asarray(learning)},
        steps=np.arange(1, ROUNDS + RESUME_ROUNDS + 1) * GAMES_PER_ROUND,
        xlabel="Completed self-play games",
        ylabel="Mean replay objective in each round",
        title="Self-play policy/value fitting; loss is not opponent strength",
        metadata=protocol,
        name="learning",
    )
    print(f"Saved AlphaZero: {output.relative_to(PROJECT_ROOT, walk_up=True)}")
    return output


if __name__ == "__main__":
    main()
