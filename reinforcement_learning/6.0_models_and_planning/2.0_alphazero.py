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

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.targets import make_target
from dl_utils.model_based_rl.game_rules import TicTacToe
from dl_utils.model_based_rl.game_search import GameNode, backup, visit_policy
from dl_utils.model_based_rl.self_play import (
    PolicyValueNetwork,
    SelfPlayReplay,
    legal_distribution,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/search_self_play/alphazero"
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


@torch.no_grad()
def search(position, network, *, method, rng, training):
    if (
        position.outcome() is not None
        or SIMULATIONS < 1
        or method not in ("puct", "uct")
    ):
        raise ValueError(
            "Search requires a live game and a positive simulation budget."
        )
    root = GameNode(position)
    counters = {
        "simulations": 0,
        "rule_steps": 0,
        "network_calls": 0,
        "root_noise_draws": 0,
    }

    def expand(node):
        if method == "puct":
            logits, value = network(torch.as_tensor(node.position.encode())[None])
            prior, _ = legal_distribution(logits, torch.as_tensor(node.legal)[None])
            node.expand(prior[0].numpy())
            counters["network_calls"] += 1
            return node.position.player * float(value[0])
        node.expand(node.legal.astype(float))
        return None

    expand(root)
    if training:
        if method != "puct":
            raise ValueError(
                "Only the declared network PUCT self-play collects training data."
            )
        root.root_noise(rng, alpha=DIRICHLET_ALPHA, fraction=ROOT_NOISE_FRACTION)
        counters["root_noise_draws"] += 1
    for _ in range(SIMULATIONS):
        node, path = root, []
        while node.expanded and node.position.outcome() is None:
            action = (
                node.select_puct(PUCT_COEFFICIENT)
                if method == "puct"
                else node.select_uct(rng, UCT_COEFFICIENT)
            )
            path.append((node, action))
            successor = node.position.move(action)
            counters["rule_steps"] += 1
            if action not in node.children:
                node.children[action] = GameNode(successor)
            node = node.children[action]
        global_value = node.position.outcome()
        if global_value is None:
            estimate = expand(node)
            if method == "puct":
                global_value = estimate
            else:
                # Plain MCTS uses uniform complete rollouts and no neural inference.
                rollout = node.position
                while rollout.outcome() is None:
                    action = int(rng.choice(np.flatnonzero(rollout.legal_mask())))
                    rollout = rollout.move(action)
                    counters["rule_steps"] += 1
                global_value = rollout.outcome()
        if global_value is None:
            raise RuntimeError(
                "A leaf must supply either its rule outcome or current-player network value."
            )
        # The global +1 perspective is converted separately for every parent player.
        backup(path, global_value)
        counters["simulations"] += 1
    return root, counters


@torch.no_grad()
def evaluate(network, *, controller, seed):
    network.eval()
    rows = []
    for opponent_id, opponent in enumerate(("random", "pure_mcts")):
        for seat in (1, -1):
            for game_index in range(EVALUATION_GAMES_PER_SEAT):
                key = seed + 1000 * opponent_id + 100 * (seat == -1) + game_index
                action_rng = np.random.default_rng(key)
                learner_rng = np.random.default_rng(key + 10000)
                opponent_rng = np.random.default_rng(key + 20000)
                position, actions = TicTacToe(), []
                costs = {
                    f"{side}_{name}": 0
                    for side in ("learner", "opponent")
                    for name in (
                        "simulations",
                        "rule_steps",
                        "network_calls",
                        "root_noise_draws",
                    )
                }
                while position.outcome() is None:
                    learner_turn = position.player == seat
                    mode = controller if learner_turn else opponent
                    if mode == "random":
                        action = int(
                            opponent_rng.choice(np.flatnonzero(position.legal_mask()))
                        )
                    elif mode == "network_only":
                        logits, _ = network(torch.as_tensor(position.encode())[None])
                        legal = position.legal_mask()
                        values = logits[0].numpy()
                        action = int(
                            action_rng.choice(
                                np.flatnonzero(legal & (values == values[legal].max()))
                            )
                        )
                        costs["learner_network_calls"] += 1
                    else:
                        root, work = search(
                            position,
                            network,
                            method="puct" if mode == "alphazero" else "uct",
                            rng=learner_rng if learner_turn else opponent_rng,
                            training=False,
                        )
                        policy = visit_policy(root.visits, root.legal, temperature=0)
                        action = int(action_rng.choice(9, p=policy))
                        for name, value in work.items():
                            costs[
                                f"{'learner' if learner_turn else 'opponent'}_{name}"
                            ] += value
                    actions.append(
                        {
                            "board": position.board,
                            "player": position.player,
                            "action": action,
                        }
                    )
                    position = position.move(action)
                global_outcome = position.outcome()
                if global_outcome is None:
                    raise RuntimeError("Evaluation must finish the actual game.")
                outcome = seat * global_outcome
                rows.append(
                    {
                        "opponent": opponent,
                        "seat": seat,
                        "game_seed": key,
                        "outcome": outcome,
                        "score": (outcome + 1) / 2,
                        "actual_moves": len(actions),
                        "learner_moves": sum(
                            move["player"] == seat for move in actions
                        ),
                        "global_outcome": global_outcome,
                        **costs,
                        "trajectory": actions,
                    }
                )
    return rows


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
    if ROUNDS < 1 or RESUME_ROUNDS < 1:
        raise ValueError(
            "Collect/train before and after a declared checkpoint boundary."
        )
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
        Path("dl_utils/model_based_rl/self_play.py"),
        Path("dl_utils/model_based_rl/game_search.py"),
        Path("dl_utils/model_based_rl/__init__.py"),
        Path("dl_utils/model_based_rl/game_rules.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/targets.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/training/experiment_reporting.py"),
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
        for round_index in range(ROUNDS + RESUME_ROUNDS):
            snapshot = make_target(network)
            # Both players collect from one frozen per-round network snapshot.
            for _ in range(GAMES_PER_ROUND):
                position, positions, moves = TicTacToe(), [], []
                while position.outcome() is None:
                    root, work = search(
                        position,
                        snapshot,
                        method="puct",
                        rng=rngs["search"],
                        training=True,
                    )
                    policy = visit_policy(
                        root.visits, root.legal, temperature=TRAIN_TEMPERATURE
                    )
                    action = int(rngs["actions"].choice(9, p=policy))
                    positions.append((position, policy.copy(), root.visits.copy()))
                    moves.append(
                        {
                            "board": position.board,
                            "player": position.player,
                            "action": action,
                            "visits": root.visits,
                            "policy": policy,
                            "search_prior": root.prior,
                        }
                    )
                    for name, value in work.items():
                        counters[name] += value
                    counters["actual_self_play_moves"] += 1
                    position = position.move(action)
                outcome = position.outcome()
                replay.add_game(positions, outcome)
                game_records.append(
                    {
                        "game": counters["games"],
                        "network_round": round_index,
                        "global_outcome": outcome,
                        "moves": moves,
                    }
                )
                counters["games"] += 1
            network.train()
            for _ in range(UPDATES_PER_ROUND):
                batch = replay.sample(BATCH_SIZE, rngs["replay"])
                logits, values = network(batch["observations"])
                _, log_probabilities = legal_distribution(logits, batch["legal"])
                # Fixed search labels and true terminal scores; no gradient through search.
                policy_loss = -(batch["policy"] * log_probabilities).sum(dim=-1).mean()
                value_loss = (values - batch["outcome"]).square().mean()
                regularization = (
                    L2_COEFFICIENT
                    * torch.stack(
                        [parameter.square().sum() for parameter in network.parameters()]
                    ).sum()
                )
                loss = policy_loss + value_loss + regularization
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                counters["updates"] += 1
                losses.append(
                    {
                        "update": counters["updates"],
                        "policy": float(policy_loss.detach()),
                        "value": float(value_loss.detach()),
                        "regularization": float(regularization.detach()),
                        "total": float(loss.detach()),
                    }
                )
            counters["rounds"] += 1
            round_scores.append(
                float(np.mean([row["total"] for row in losses[-UPDATES_PER_ROUND:]]))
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
        if counters["updates"] <= updates_at_restore:
            raise RuntimeError(
                "A freshly restored policy/value network must perform resumed updates."
            )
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
