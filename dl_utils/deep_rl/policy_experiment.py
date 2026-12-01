"""Compare episodic policy updates on CartPole-v1 with matched episode budgets."""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    greedy_discrete,
    load_checkpoint,
    save_checkpoint,
)
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json


@dataclass(frozen=True)
class PolicyExperiment:
    seeds: tuple[int, ...] = (7, 19)
    episodes: int = 150
    resume_episodes: int = 4
    max_episode_steps: int = CartPole.default_max_episode_steps
    hidden_dim: int = 64
    gamma: float = 0.98
    actor_lr: float = 5e-4
    value_lr: float = 1e-3
    evaluation_episodes: int = 10


@dataclass(frozen=True)
class PolicyMethod:
    train_episode: Callable
    use_value: bool = True


def _new_objects(settings, use_value):
    actor = CategoricalActor(
        CartPole.observation_dim,
        CartPole.num_actions,
        settings.hidden_dim,
    )
    value = (
        ValueNetwork(CartPole.observation_dim, settings.hidden_dim)
        if use_value
        else None
    )
    models: dict[str, torch.nn.Module] = {"actor": actor}
    optimizers = {"actor": torch.optim.Adam(actor.parameters(), lr=settings.actor_lr)}
    if value is not None:
        models["value"] = value
        optimizers["value"] = torch.optim.Adam(value.parameters(), lr=settings.value_lr)
    return actor, value, models, optimizers


def _run_seed(output, name, method, seed, settings):
    started = time.perf_counter()
    torch.manual_seed(seed)
    actor, value, models, optimizers = _new_objects(settings, method.use_value)
    factory = partial(CartPole, max_episode_steps=settings.max_episode_steps)
    evaluation_seeds = np.arange(settings.evaluation_episodes) + seed * 100
    initial = evaluate_policy(
        factory, greedy_discrete(actor), evaluation_seeds + 800000, gamma=settings.gamma
    )
    actor.train()
    run_dir = output / f"{name}_seed{seed}"
    run_dir.mkdir()
    returns, actor_losses, value_losses = [], [], []
    counters = {
        "episodes": 0,
        "environment_steps": 0,
        "updates": 0,
        "actor_updates": 0,
        "value_updates": 0,
    }
    updates_at_restore = 0
    for filename, budget in (
        ("training.pth", settings.episodes),
        ("final.pth", settings.resume_episodes),
    ):
        for episode in tqdm(
            range(counters["episodes"], counters["episodes"] + budget),
            desc=f"{name} seed={seed}",
            unit="episode",
        ):
            score, length, actor_batch, value_batch = method.train_episode(
                factory(),
                seed * 10000 + episode,
                actor,
                value,
                optimizers,
                gamma=settings.gamma,
            )
            returns.append(score)
            actor_losses.extend(actor_batch)
            value_losses.extend(value_batch)
            counters["episodes"] += 1
            counters["environment_steps"] += length
            counters["actor_updates"] += len(actor_batch)
            counters["value_updates"] += len(value_batch)
            counters["updates"] = counters["actor_updates"]
        path = run_dir / filename
        save_checkpoint(
            path,
            models=models,
            optimizers=optimizers,
            counters=counters,
            boundary="episode",
            extra={"method": name, "seed": seed},
        )
        actor, value, models, optimizers = _new_objects(settings, method.use_value)
        restored = load_checkpoint(
            path, models=models, optimizers=optimizers, boundary="episode"
        )
        counters = restored["counters"]
        if filename == "training.pth":
            updates_at_restore = counters["updates"]
    final = evaluate_policy(
        factory, greedy_discrete(actor), evaluation_seeds + 900000, gamma=settings.gamma
    )
    np.savez_compressed(
        run_dir / "records.npz",
        allow_pickle=False,
        training_returns=returns,
        actor_losses=actor_losses,
        value_losses=value_losses,
        **{f"initial_{k}": v for k, v in initial.items()},
        **{f"final_{k}": v for k, v in final.items()},
    )
    record = {
        "method": name,
        "seed": seed,
        **counters,
        "resumed_updates": counters["updates"] - updates_at_restore,
        "evaluation_steps": int(initial["lengths"].sum() + final["lengths"].sum()),
        "initial_mean": float(initial["returns"].mean()),
        "loaded_final_mean": float(final["returns"].mean()),
        "seconds": time.perf_counter() - started,
    }
    return returns, record


def run_policy_experiment(
    output_dir,
    settings: PolicyExperiment,
    methods: dict[str, PolicyMethod],
    *,
    title,
    options,
):
    torch.set_num_threads(1)
    output = create_run(
        output_dir,
        {
            **asdict(settings),
            "environment": CartPole.env_id,
            "methods": list(methods),
            **options,
        },
        project_root=infer_project_root(),
    )
    histories, scores = {k: [] for k in methods}, {k: [] for k in methods}
    records = []
    for (name, method), seed in product(methods.items(), settings.seeds):
        returns, record = _run_seed(output, name, method, seed, settings)
        histories[name].append(returns)
        scores[name].append([record["loaded_final_mean"]])
        records.append(record)
        print(record, flush=True)
    episodes = settings.episodes + settings.resume_episodes
    save_report(
        output,
        {k: np.asarray(v) for k, v in histories.items()},
        steps=np.arange(1, episodes + 1),
        xlabel="Complete training episodes",
        ylabel="Realized episode reward",
        title=title,
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in scores.items()},
        steps=np.array([episodes]),
        xlabel="Fixed episode budget including resumed phase",
        ylabel="Independent post-load greedy reward",
        title=title,
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "torch": torch.__version__,
            "records": records,
            "seed_recipe": "Training uses 10000 * seed + episode. Evaluation uses offset + 100 * seed + episode, with offsets 800000 (initial) and 900000 (final).",
        },
    )
    print(output)
    return output
