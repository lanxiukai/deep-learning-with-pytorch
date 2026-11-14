"""QR-DQN versus scalar DQN at matched real-data and learner budgets.

Input: fully observed DiscreteBalance; scalar Huber or midpoint quantile-Huber.
Output: unique config/source/raw records, full recovery state, real evaluation
and costs. Retained extension: current 7.1 section6.1 is a map-only pointer,
ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
Historical pinned tutorial: 7.3f, QR equations (4.1),(4.3),(4.4), ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc; it is no longer a current tutorial.
CPU PyTorch; no data/GPU. Quantile means select actions, not tail-risk scores.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.distributional import (
    QuantileQ,
    quantile_huber_loss,
    quantile_targets,
)
from dl_utils.deep_rl.environments import DiscreteBalance
from dl_utils.deep_rl.evaluation import evaluate_policy
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.deep_rl.replay import ReplayBuffer
from dl_utils.deep_rl.targets import hard_update, make_target
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/deep_rl/qr_dqn"
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"
METHODS = ("scalar_dqn", "qr_dqn")
SEEDS = (0, 1)
REAL_STEPS = 4000
AUTO_RESTORE_STEP = 2000
HORIZON = 80
HIDDEN_DIM = 64
NUM_QUANTILES = 32
KAPPA = 1.0
GAMMA = 0.98
LEARNING_RATE = 1e-3
WARMUP = 128
BATCH_SIZE = 64
REPLAY_CAPACITY = 12000
TARGET_INTERVAL = 100
EPSILON_DECAY_STEPS = 3000
EVALUATE_EVERY = 1000
EVALUATION_EPISODES = 10
RECORD_WINDOW = 100


def new_objects(method):
    online = (
        QuantileQ(3, 3, NUM_QUANTILES, HIDDEN_DIM)
        if method == "qr_dqn"
        else DiscreteQ(3, 3, HIDDEN_DIM)
    )
    target = make_target(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=LEARNING_RATE)
    return online, target, optimizer, ReplayBuffer(REPLAY_CAPACITY, 3, discrete=True)


def action_values(model, observations, method):
    outputs = model(observations)
    return outputs.mean(-1) if method == "qr_dqn" else outputs


def evaluate(model, method, seed, phase=0):
    model.eval()

    @torch.no_grad()
    def action(observation):
        return int(
            action_values(model, torch.as_tensor(observation)[None], method)
            .argmax(-1)
            .item()
        )

    result = evaluate_policy(
        lambda: DiscreteBalance(HORIZON),
        action,
        np.arange(EVALUATION_EPISODES) + 10_000_000 + seed * 10000 + phase * 1000,
        gamma=GAMMA,
    )
    model.train()
    return result


def main():
    if (
        not SEEDS
        or not WARMUP >= BATCH_SIZE > 0
        or not WARMUP < AUTO_RESTORE_STEP < REAL_STEPS
    ):
        raise ValueError(
            "Require seeds, replay warmup and an intermediate recovery budget."
        )
    if (
        min(TARGET_INTERVAL, EVALUATE_EVERY, RECORD_WINDOW, EVALUATION_EPISODES) < 1
        or REAL_STEPS % EVALUATE_EVERY
        or REAL_STEPS % RECORD_WINDOW
    ):
        raise ValueError(
            "Use positive copy/evaluation intervals and aligned fixed report budgets."
        )
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.1 section6.1 map-only; retained QR-DQN extension",
            "historical_theory_ref": HISTORICAL_THEORY_REF,
            "historical_theory": "7.3f QR-DQN equations4.1,4.3,4.4 (removed current tutorial)",
            "methods": METHODS,
            "seeds": SEEDS,
            "real_steps": REAL_STEPS,
            "restore_step": AUTO_RESTORE_STEP,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "num_quantiles": NUM_QUANTILES,
            "kappa": KAPPA,
            "gamma": GAMMA,
            "lr": LEARNING_RATE,
            "warmup": WARMUP,
            "batch_size": BATCH_SIZE,
            "replay_capacity": REPLAY_CAPACITY,
            "target_interval_learner_updates": TARGET_INTERVAL,
            "epsilon": f"1 to .05 over {EPSILON_DECAY_STEPS} real transitions",
            "evaluation_episodes": EVALUATION_EPISODES,
            "target_selection": "Target-network action means and target-network locations; no Double selection",
            "loss": "Scalar Huber/kappa; QR pairwise midpoint weights, mean over B*K*K and Huber/kappa",
            "seed_recipe": "torch=seed; behavior=seed+1100; replay=seed+1200; train resets=seed*100000+reset_index; independent eval=10000000+10000*seed+1000*phase+episode",
            "scope": "Mean-return control; return quantiles are not training-seed uncertainty or a risk-sensitive objective",
            "not_implemented": ["C51", "IQN", "Rainbow"],
            "torch": str(torch.__version__),
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/distributional.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/replay.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/training/checkpoints.py"),
            Path("dl_utils/runtime/randomness.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    evaluations, training_curves, records = (
        {method: [] for method in METHODS},
        {method: [] for method in METHODS},
        [],
    )
    for method in METHODS:
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            online, target, optimizer, replay = new_objects(method)
            parameter_count = sum(
                parameter.numel() for parameter in online.parameters()
            )
            rngs = {
                "behavior": np.random.default_rng(seed + 1100),
                "replay": np.random.default_rng(seed + 1200),
            }
            counters = {
                "environment_steps": 0,
                "updates": 0,
                "resumed_updates": 0,
                "target_copies": 0,
                "resets": 1,
                "collected_segments": 0,
                "collector_cutoffs": 0,
                "evaluation_steps": 0,
            }
            initial = evaluate(online, method, seed)
            counters["evaluation_steps"] += int(initial["lengths"].sum())
            eval_records = [{"real_steps": 0, **initial}]
            losses = []
            raw = {
                name: []
                for name in (
                    "observations",
                    "actions",
                    "rewards",
                    "next_observations",
                    "terminated",
                    "truncated",
                    "collector_cutoff",
                    "epsilon",
                )
            }
            env = DiscreteBalance(HORIZON)
            observation = env.reset(seed * 100000)
            directory = output / f"{method}-seed-{seed}"
            directory.mkdir()
            while counters["environment_steps"] < REAL_STEPS:
                epsilon = max(
                    0.05, 1 - 0.95 * counters["environment_steps"] / EPSILON_DECAY_STEPS
                )
                if rngs["behavior"].random() < epsilon:
                    action = int(rngs["behavior"].integers(3))
                else:
                    with torch.no_grad():
                        action = int(
                            action_values(
                                online, torch.as_tensor(observation)[None], method
                            )
                            .argmax(-1)
                            .item()
                        )
                next_observation, reward, terminated, truncated, _ = env.step(action)
                boundary = counters["environment_steps"] + 1 in (
                    AUTO_RESTORE_STEP,
                    REAL_STEPS,
                )
                collector_cutoff = boundary and not (terminated or truncated)
                truncated = truncated or collector_cutoff
                replay.add(
                    observation, action, reward, next_observation, terminated, truncated
                )
                for name, value in (
                    ("observations", observation.copy()),
                    ("actions", action),
                    ("rewards", reward),
                    ("next_observations", next_observation.copy()),
                    ("terminated", terminated),
                    ("truncated", truncated),
                    ("collector_cutoff", collector_cutoff),
                    ("epsilon", epsilon),
                ):
                    raw[name].append(value)
                counters["environment_steps"] += 1
                counters["collector_cutoffs"] += int(collector_cutoff)
                if len(replay) >= WARMUP:
                    batch = replay.sample(BATCH_SIZE, rngs["replay"])
                    if method == "qr_dqn":
                        assert isinstance(online, QuantileQ)
                        labels = quantile_targets(
                            target,
                            batch["next_obs"],
                            batch["rewards"],
                            batch["terminated"],
                            GAMMA,
                        )
                        prediction = online(batch["obs"])[
                            torch.arange(BATCH_SIZE), batch["actions"]
                        ]
                        loss = quantile_huber_loss(
                            prediction, labels, online.taus, KAPPA
                        )
                    else:
                        with torch.no_grad():
                            labels = batch["rewards"].clone()
                            live = ~batch["terminated"][:, 0].bool()
                            if live.any():
                                labels[live] += (
                                    GAMMA
                                    * target(batch["next_obs"][live])
                                    .max(-1, keepdim=True)
                                    .values
                                )
                        prediction = online(batch["obs"]).gather(
                            -1, batch["actions"][:, None]
                        )
                        loss = F.smooth_l1_loss(prediction, labels, beta=KAPPA)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                    optimizer.step()
                    counters["updates"] += 1
                    counters["resumed_updates"] += int(
                        counters["environment_steps"] > AUTO_RESTORE_STEP
                    )
                    if counters["updates"] % TARGET_INTERVAL == 0:
                        hard_update(target, online)
                        counters["target_copies"] += 1
                    losses.append(float(loss.detach()))
                observation = next_observation
                if terminated or truncated:
                    counters["collected_segments"] += 1
                if counters["environment_steps"] == AUTO_RESTORE_STEP:
                    save_checkpoint(
                        directory / "training.pth",
                        models={"online": online, "target": target},
                        optimizers={"q": optimizer},
                        counters=counters,
                        boundary="update",
                        rngs=rngs,
                        replay=replay,
                        extra={
                            "raw": raw,
                            "losses": losses,
                            "evaluations": eval_records,
                            "method": method,
                            "seed": seed,
                        },
                    )
                    online, target, optimizer, replay = new_objects(method)
                    state = load_checkpoint(
                        directory / "training.pth",
                        models={"online": online, "target": target},
                        optimizers={"q": optimizer},
                        boundary="update",
                        rngs=rngs,
                        replay=replay,
                    )
                    counters = state["counters"]
                    raw, losses, eval_records = [
                        state["extra"][name]
                        for name in ("raw", "losses", "evaluations")
                    ]
                if (terminated or truncated) and counters[
                    "environment_steps"
                ] < REAL_STEPS:
                    env = DiscreteBalance(HORIZON)
                    observation = env.reset(seed * 100000 + counters["resets"])
                    counters["resets"] += 1
                if counters["environment_steps"] % EVALUATE_EVERY == 0:
                    result = evaluate(online, method, seed)
                    counters["evaluation_steps"] += int(result["lengths"].sum())
                    eval_records.append(
                        {"real_steps": counters["environment_steps"], **result}
                    )
            save_checkpoint(
                directory / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                counters=counters,
                boundary="update",
                rngs=rngs,
                replay=replay,
                extra={
                    "raw": raw,
                    "losses": losses,
                    "evaluations": eval_records,
                    "method": method,
                    "seed": seed,
                },
            )
            reference = evaluate(online, method, seed, phase=1)
            online, target, optimizer, replay = new_objects(method)
            load_checkpoint(
                directory / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                boundary="update",
                rngs=rngs,
                replay=replay,
            )
            final = evaluate(online, method, seed, phase=1)
            for key in final:
                np.testing.assert_array_equal(final[key], reference[key])
            counters["evaluation_steps"] += int(
                final["lengths"].sum() + reference["lengths"].sum()
            )
            np.savez_compressed(
                directory / "records.npz",
                allow_pickle=False,
                losses=losses,
                **{name: np.asarray(values) for name, values in raw.items()},
                **{f"loaded_{name}": value for name, value in final.items()},
            )
            write_json(directory / "evaluations.json", eval_records)
            evaluations[method].append(
                [float(result["returns"].mean()) for result in eval_records]
            )
            training_curves[method].append(
                np.asarray(raw["rewards"]).reshape(-1, RECORD_WINDOW).mean(-1)
            )
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "parameters": parameter_count,
                    "initial_return": float(initial["returns"].mean()),
                    "loaded_return": float(final["returns"].mean()),
                    "batch_draws": counters["updates"] * BATCH_SIZE,
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {method: np.asarray(values) for method, values in evaluations.items()},
        steps=np.arange(0, REAL_STEPS + 1, EVALUATE_EVERY),
        xlabel="Real training transitions",
        ylabel="Independent greedy evaluation return",
        title="Scalar DQN versus QR-DQN: mean-return control",
        name="evaluation",
    )
    save_report(
        output,
        {method: np.asarray(values) for method, values in training_curves.items()},
        steps=np.arange(RECORD_WINDOW, REAL_STEPS + 1, RECORD_WINDOW),
        xlabel="Real training transitions",
        ylabel="Observed reward per transition in disjoint windows",
        title="Matched real-data budgets",
        name="training",
    )
    parameter_counts = {record["method"]: record["parameters"] for record in records}
    parameter_difference = (
        parameter_counts["qr_dqn"] - parameter_counts["scalar_dqn"]
        if "qr_dqn" in parameter_counts and "scalar_dqn" in parameter_counts
        else None
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "records": records,
            "theory_ref": THEORY_REF,
            "historical_theory_ref": HISTORICAL_THEORY_REF,
            "parameter_counts": parameter_counts,
            "quantile_minus_scalar_parameters": parameter_difference,
            "recovery": "Update boundary after a recorded external collector cutoff; new seeded reset, no saved environment state",
            "interpretation": "Quantile locations represent return variability; across-run bands represent training variability; no risk objective or calibration claim",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
