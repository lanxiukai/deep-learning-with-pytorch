"""Known-rule search and self-play policy-value computation."""

import numpy as np
import torch

from dl_utils.deep_rl.targets import make_target
from dl_utils.model_based_rl.game_rules import TicTacToe
from dl_utils.model_based_rl.game_search import GameNode, backup, visit_policy
from dl_utils.model_based_rl.self_play import legal_distribution


def train_alphazero_round(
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
    *,
    batch_size,
    games_per_round,
    l2_coefficient,
    train_temperature,
    updates_per_round,
):
    """Collect self-play games and optimize one policy-value training round."""
    snapshot = make_target(network)
    # Both players collect from one frozen per-round network snapshot.
    for _ in range(games_per_round):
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
                root.visits, root.legal, temperature=train_temperature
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
    for _ in range(updates_per_round):
        batch = replay.sample(batch_size, rngs["replay"])
        logits, values = network(batch["observations"])
        _, log_probabilities = legal_distribution(logits, batch["legal"])
        # Fixed search labels and true terminal scores; no gradient through search.
        policy_loss = -(batch["policy"] * log_probabilities).sum(dim=-1).mean()
        value_loss = (values - batch["outcome"]).square().mean()
        regularization = (
            l2_coefficient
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
        float(np.mean([row["total"] for row in losses[-updates_per_round:]]))
    )


@torch.no_grad()
def search_position(
    position,
    network,
    *,
    method,
    rng,
    training,
    simulations,
    dirichlet_alpha,
    root_noise_fraction,
    puct_coefficient,
    uct_coefficient,
):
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
        root.root_noise(rng, alpha=dirichlet_alpha, fraction=root_noise_fraction)
        counters["root_noise_draws"] += 1
    for _ in range(simulations):
        node, path = root, []
        while node.expanded and node.position.outcome() is None:
            action = (
                node.select_puct(puct_coefficient)
                if method == "puct"
                else node.select_uct(rng, uct_coefficient)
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
        # The global +1 perspective is converted separately for every parent player.
        backup(path, global_value)
        counters["simulations"] += 1
    return root, counters


@torch.no_grad()
def evaluate_matches(
    network,
    *,
    controller,
    seed,
    search,
    evaluation_games_per_seat,
):
    network.eval()
    rows = []
    for opponent_id, opponent in enumerate(("random", "pure_mcts")):
        for seat in (1, -1):
            for game_index in range(evaluation_games_per_seat):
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
