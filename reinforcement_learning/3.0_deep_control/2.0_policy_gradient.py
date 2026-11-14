"""Full-return REINFORCE, prior baseline and one-step advantage actor-critic.

Input: one true finite-horizon balance task; output: real learning/evaluation,
checkpoint reload/resumed updates, losses and counters. CPU PyTorch only.
REINFORCE uses gamma^t and episode-summed loss; baseline is frozen before fit.
The historical key "a2c" names this single-environment online one-step method;
it is not a synchronous multi-environment multistep implementation.
Current reading: 7.3b, ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
"""

import time
from pathlib import Path

import numpy as np
import torch

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import DiscreteBalance
from dl_utils.deep_rl.evaluation import evaluate_policy, greedy_discrete
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/deep_rl/policy_gradient"
SEEDS = (7, 19)
METHODS = ("reinforce", "reinforce_baseline", "a2c")
NUM_EPISODES = 150
RESUME_EPISODES = 2
HORIZON = 80
HIDDEN_DIM = 64
GAMMA = 0.98
ACTOR_LR = 5e-4
VALUE_LR = 1e-3
VALUE_FIT_STEPS = 5
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"


def new_objects(method):
    actor = CategoricalActor(3, 3, HIDDEN_DIM)
    value = None if method == "reinforce" else ValueNetwork(3, HIDDEN_DIM)
    models: dict[str, torch.nn.Module] = {"actor": actor}
    optimizers = {"actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)}
    if value is not None:
        models["value"] = value
        optimizers["value"] = torch.optim.Adam(value.parameters(), lr=VALUE_LR)
    return actor, value, models, optimizers


def main():
    if NUM_EPISODES < 1 or RESUME_EPISODES < 1 or VALUE_FIT_STEPS < 1:
        raise ValueError(
            "Training, resumed episodes and value fitting must be positive."
        )
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.3b REINFORCE, learned baseline and one-step advantage actor-critic",
            "seeds": SEEDS,
            "methods": METHODS,
            "episodes": NUM_EPISODES,
            "resume_episodes": RESUME_EPISODES,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "actor_lr": ACTOR_LR,
            "value_lr": VALUE_LR,
            "value_fit_steps": VALUE_FIT_STEPS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "objective": "Initial-state discounted finite-task return; gamma^t time weights; MC loss sums within each episode",
            "baseline_timing": "Freeze prior value predictions before current return fitting; actor updated before critic fits current episode",
            "historical_method_key": "a2c means single-environment online one-step advantage actor-critic; synchronous multienvironment multistep A2C is not implemented",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/__init__.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/recurrent.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/deep_rl/replay.py"),
            Path("dl_utils/deep_rl/distributional.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    histories, scores, records = {}, {}, []
    for method in METHODS:
        histories[method], scores[method] = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            started = time.perf_counter()
            actor, value, models, optimizers = new_objects(method)
            factory = lambda: DiscreteBalance(HORIZON)
            initial = evaluate_policy(
                factory,
                greedy_discrete(actor),
                np.arange(EVALUATION_EPISODES) + seed * 100 + 800000,
                gamma=GAMMA,
            )
            actor.train()
            counters = {
                "episodes": 0,
                "environment_steps": 0,
                "updates": 0,
                "actor_updates": 0,
                "value_updates": 0,
            }
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            returns, actor_losses, value_losses = [], [], []
            updates_at_restore = 0
            for episode in range(NUM_EPISODES + RESUME_EPISODES):
                env = factory()
                obs = env.reset(seed * 10000 + episode)
                observations, actions, rewards = [], [], []
                step = 0
                while True:
                    tensor_obs = torch.as_tensor(obs)[None]
                    distribution = actor.distribution(tensor_obs)
                    action = int(distribution.sample().item())
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    if method == "a2c":
                        assert value is not None
                        prediction = value(tensor_obs)
                        with torch.no_grad():
                            target = torch.tensor([[reward]]) + GAMMA * (
                                not terminated
                            ) * value(torch.as_tensor(next_obs)[None])
                            advantage = target - prediction
                        value_loss = 0.5 * (prediction - target).square().mean()
                        actor_loss = (
                            -(GAMMA**step)
                            * advantage.detach().squeeze()
                            * distribution.log_prob(torch.tensor([action])).squeeze()
                        )
                        optimizers["value"].zero_grad()
                        value_loss.backward()
                        torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
                        optimizers["value"].step()
                        optimizers["actor"].zero_grad()
                        actor_loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                        optimizers["actor"].step()
                        counters["updates"] += 1
                        counters["actor_updates"] += 1
                        counters["value_updates"] += 1
                        actor_losses.append(float(actor_loss.detach()))
                        value_losses.append(float(value_loss.detach()))
                    observations.append(obs.copy())
                    actions.append(action)
                    rewards.append(reward)
                    counters["environment_steps"] += 1
                    obs, step = next_obs, step + 1
                    if terminated or truncated:
                        if truncated:
                            raise RuntimeError(
                                "REINFORCE comparison requires complete true finite-task episodes."
                            )
                        break
                if method != "a2c":
                    # Actor stayed fixed during the complete episode.
                    batch_obs = torch.as_tensor(np.asarray(observations))
                    targets = np.empty(len(rewards), dtype=np.float32)
                    tail = 0.0
                    for time_index in range(len(rewards) - 1, -1, -1):
                        tail = rewards[time_index] + GAMMA * tail
                        targets[time_index] = tail
                    target = torch.as_tensor(targets)[:, None]
                    with torch.no_grad():
                        old_baseline = (
                            torch.zeros_like(target)
                            if value is None
                            else value(batch_obs)
                        )
                        advantage = target - old_baseline
                    log_prob = actor.distribution(batch_obs).log_prob(
                        torch.tensor(actions)
                    )[:, None]
                    time_weights = (
                        GAMMA
                        ** torch.arange(len(rewards), dtype=torch.float32)[:, None]
                    )
                    actor_loss = -(time_weights * advantage.detach() * log_prob).sum()
                    optimizers["actor"].zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    optimizers["actor"].step()
                    counters["updates"] += 1
                    counters["actor_updates"] += 1
                    actor_losses.append(float(actor_loss.detach()))
                    if value is not None:
                        for _ in range(VALUE_FIT_STEPS):
                            value_loss = (
                                0.5
                                * (value(batch_obs) - target.detach()).square().mean()
                            )
                            optimizers["value"].zero_grad()
                            value_loss.backward()
                            torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
                            optimizers["value"].step()
                            counters["value_updates"] += 1
                            value_losses.append(float(value_loss.detach()))
                returns.append(sum(rewards))
                counters["episodes"] += 1
                if counters["episodes"] == NUM_EPISODES:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        counters=counters,
                        boundary="episode",
                        extra={"method": method, "seed": seed},
                    )
                    actor, value, models, optimizers = new_objects(method)
                    restored = load_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        boundary="episode",
                    )
                    counters = restored["counters"]
                    updates_at_restore = counters["updates"]
            save_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                counters=counters,
                boundary="episode",
                extra={"method": method, "seed": seed},
            )
            actor, value, models, optimizers = new_objects(method)
            load_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                boundary="episode",
            )
            final = evaluate_policy(
                factory,
                greedy_discrete(actor),
                np.arange(EVALUATION_EPISODES) + seed * 100 + 900000,
                gamma=GAMMA,
            )
            histories[method].append(returns)
            scores[method].append([float(final["returns"].mean())])
            np.savez_compressed(
                run_dir / "records.npz",
                allow_pickle=False,
                training_returns=returns,
                actor_losses=actor_losses,
                value_losses=value_losses,
                **{f"initial_{k}": v for k, v in initial.items()},
                **{f"final_{k}": v for k, v in final.items()},
            )
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "resumed_updates": counters["updates"] - updates_at_restore,
                    "evaluation_steps": int(
                        initial["lengths"].sum() + final["lengths"].sum()
                    ),
                    "initial_mean": float(initial["returns"].mean()),
                    "loaded_final_mean": float(final["returns"].mean()),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {k: np.asarray(v) for k, v in histories.items()},
        steps=np.arange(1, NUM_EPISODES + RESUME_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Realized episode reward",
        title="Policy gradient: full return versus one-step bootstrap",
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in scores.items()},
        steps=np.array([NUM_EPISODES + RESUME_EPISODES]),
        xlabel="Fixed episode budget including resumed phase",
        ylabel="Independent post-load greedy reward",
        title="Policy-gradient direct comparison",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "seed_recipe": "torch=seed; episode reset=seed*10000+episode; independent initial/final evaluation=800000/900000+100*seed+episode",
            "baseline": "Prior value snapshot, never fitted to current episode before actor weights",
            "a2c": "Historical key: single-environment online one-step advantage actor-critic; old critic signal, critic then actor, gamma^t; no synchronous multienvironment multistep implementation",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
