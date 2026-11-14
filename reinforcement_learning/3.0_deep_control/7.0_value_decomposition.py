"""Independent DQN, VDN and QMIX on one genuinely multi-step cooperative task.

Retained extension: current 7.1 section6.5 is a map-only pointer, ai-notebooks
a9023afa71ebca097dffabf786d770534a16848c.
Historical pinned tutorial: 7.4m-cooperative-multi-agent-rl.md sections1-4,
ai-notebooks@16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc; no longer current.
Teaching choices: two feedforward agents, sufficient own dynamics/time/role
input for a memory-free shortest-path policy, coupled shared reward, aligned
whole-episode replay with padding. Local reward processes are not independent
MDPs. Global state enters only the training mixer. Default targets choose and
evaluate each legal action with target utilities (ordinary DQN, not Double DQN).
The independent_dqn label avoids confusion with offline Implicit Q-Learning.
No MAPPO/MADDPG implementation or general partially observed QMIX guarantee.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.cooperative import (
    AgentUtilities,
    QMixer,
    VDNMixer,
    decentralized_actions,
    target_utilities,
)
from dl_utils.deep_rl.cooperative_env import CooperativeReach
from dl_utils.deep_rl.joint_replay import JointReplay
from dl_utils.deep_rl.targets import hard_update, make_target
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = (
    PROJECT_ROOT
    / "output/reinforcement_learning/cooperative_multi_agent/value_decomposition"
)
METHODS = ("independent_dqn", "vdn", "qmix")
SEEDS = (17, 31)
REAL_STEPS = 1200
RESUME_STEPS = 60
HORIZON = 6
WIDTH = 32
MIXER_WIDTH = 16
BATCH_EPISODES = 8
REPLAY_EPISODES = 512
WARMUP_STEPS = 64
LEARNING_RATE = 5e-4
GAMMA = 0.95
TARGET_EVERY_UPDATES = 64
EPSILON_START = 1.0
EPSILON_FINAL = 0.05
EPSILON_DECAY_STEPS = 800
EVALUATION_EPISODES = 40
RECORD_EVERY = 60
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def new_objects(method):
    task = CooperativeReach(HORIZON)
    agents = AgentUtilities(
        task.observation_dim, task.num_agents, task.num_actions, WIDTH
    )
    mixer = (
        QMixer(task.state_dim, task.num_agents, MIXER_WIDTH)
        if method == "qmix"
        else VDNMixer()
    )
    models = {
        "agents": agents,
        "mixer": mixer,
        "target_agents": make_target(agents),
        "target_mixer": make_target(mixer),
    }
    optimizer = torch.optim.Adam(
        [*agents.parameters(), *mixer.parameters()], lr=LEARNING_RATE
    )
    return models, {"joint": optimizer}, JointReplay(REPLAY_EPISODES, HORIZON)


@torch.no_grad()
def evaluate(agents, *, seed):
    agents.eval()
    rng = np.random.default_rng(seed + 10000)
    rows = []
    for episode in range(EVALUATION_EPISODES):
        task = CooperativeReach(HORIZON)
        observations, state, legal = task.reset(seed + episode)
        total, trajectory = 0.0, []
        while True:
            # No state/mixer/target is accepted by this execution API.
            actions = decentralized_actions(
                agents, observations, legal, epsilon=0.0, rng=rng
            )
            successor, next_state, next_legal, reward, terminated, truncated, info = (
                task.step(actions)
            )
            trajectory.append(
                {
                    "local_observations": observations,
                    "state_for_record_only": state,
                    "legal": legal,
                    "joint_actions": actions,
                    "team_reward": reward,
                    "next_local_observations": successor,
                    "next_state_for_record_only": next_state,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            total += reward
            observations, state, legal = successor, next_state, next_legal
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": episode,
                "reset_seed": seed + episode,
                "return": total,
                "success": info["success"],
                "joint_steps": len(trajectory),
                "individual_actions": task.num_agents * len(trajectory),
                "trajectory": trajectory,
            }
        )
    return {
        "episodes": rows,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "success_rate": float(np.mean([row["success"] for row in rows])),
    }


def main():
    if REAL_STEPS < WARMUP_STEPS or RESUME_STEPS < 1 or EPSILON_DECAY_STEPS < 1:
        raise ValueError("Require valid real warmup/resume and exploration budgets.")
    torch.set_num_threads(1)
    protocol = {
        "theory_source": f"ai-notebooks@{THEORY_REF}",
        "guide": "7.1 section6.5 map-only; retained cooperative value-decomposition extension",
        "historical_theory_ref": HISTORICAL_THEORY_REF,
        "historical_guide": "7.4m-cooperative-multi-agent-rl.md sections1-4 (removed current tutorial)",
        "task": "two agents, four cells, fixed shared goal3; synchronous multi-step transitions",
        "reward": "one coupled scalar: .2*change(product(position_i/3))-.02 +joint_success -.5*true_horizon_failure",
        "local_information": "own one-hot position, public remaining task time, own public identity; no other position/global state",
        "memory": "own transition is Markov and a shortest-path greedy policy needs no hidden history; shared reward is still coupled",
        "state_use": "both positions+time: current/target QMIX mixer training only; absent from execution API",
        "target": "target utilities both choose/evaluate next local legal maxima; target mixer reads next state; no Double DQN",
        "endings": "joint goal or finite task horizon truly terminate; external collector cutoff bootstraps from actual successor",
        "padding": "filled mask excludes padding; terminal/padded next action sets are not maximized",
        "target_sync": "all utility and mixer parameters together, on gradient-update clock",
        "limitations": "small feedforward sufficient-policy task, not arbitrary partial-observation or nonmonotone representation coverage",
        "selection": "last fixed real-step budget; independent loaded decentralized evaluation",
    }
    config = {
        "methods": METHODS,
        "seeds": SEEDS,
        "real_joint_steps": REAL_STEPS,
        "resumed_joint_steps": RESUME_STEPS,
        "horizon": HORIZON,
        "utility_width": WIDTH,
        "mixer_width": MIXER_WIDTH,
        "batch_episodes": BATCH_EPISODES,
        "replay_episodes": REPLAY_EPISODES,
        "warmup_steps": WARMUP_STEPS,
        "learning_rate": LEARNING_RATE,
        "gamma": GAMMA,
        "target_every_updates": TARGET_EVERY_UPDATES,
        "epsilon_start": EPSILON_START,
        "epsilon_final": EPSILON_FINAL,
        "epsilon_decay_joint_steps": EPSILON_DECAY_STEPS,
        "evaluation_episodes": EVALUATION_EPISODES,
        "record_every": RECORD_EVERY,
        "torch_version": str(torch.__version__),
        "threads": 1,
        "seed_recipe": "Torch init=seed; PCG64 actions/replay=seed+100/200; real resets=seed*100000+episode; evaluation independent seed+50000/60000",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/deep_rl/cooperative.py"),
        Path("dl_utils/deep_rl/__init__.py"),
        Path("dl_utils/deep_rl/cooperative_env.py"),
        Path("dl_utils/deep_rl/joint_replay.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/targets.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/training/experiment_reporting.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    write_json(output / "protocol.json", protocol)
    score_curves, success_curves, reward_curves, metrics = {}, {}, {}, []
    for method in METHODS:
        scores, successes, windows = [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            rngs = {
                "actions": np.random.default_rng(seed + 100),
                "replay": np.random.default_rng(seed + 200),
            }
            models, optimizers, replay = new_objects(method)
            agents, mixer, target_agents, target_mixer = (
                models[name]
                for name in ("agents", "mixer", "target_agents", "target_mixer")
            )
            optimizer = optimizers["joint"]
            initial = evaluate(agents, seed=seed + 50000)
            agents.train()
            mixer.train()
            counters = {
                "joint_steps": 0,
                "individual_actions": 0,
                "episodes": 0,
                "updates": 0,
                "target_syncs": 0,
                "collector_cutoffs": 0,
                "sampled_valid_joint_transitions": 0,
                "sampled_padding_positions": 0,
            }
            episodes, losses, rewards = [], [], []
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            started, updates_at_restore = perf_counter(), 0
            for phase, boundary in enumerate((REAL_STEPS, REAL_STEPS + RESUME_STEPS)):
                while counters["joint_steps"] < boundary:
                    task = CooperativeReach(HORIZON)
                    observations, state, legal = task.reset(
                        seed * 100000 + counters["episodes"]
                    )
                    episode = {
                        name: []
                        for name in (
                            "observations",
                            "states",
                            "legal",
                            "actions",
                            "rewards",
                            "next_observations",
                            "next_states",
                            "next_legal",
                            "terminated",
                            "truncated",
                            "episode_ids",
                            "step_ids",
                        )
                    }
                    start_step = counters["joint_steps"]
                    while True:
                        epsilon = max(
                            EPSILON_FINAL,
                            EPSILON_START
                            - (EPSILON_START - EPSILON_FINAL)
                            * counters["joint_steps"]
                            / EPSILON_DECAY_STEPS,
                        )
                        actions = decentralized_actions(
                            agents,
                            observations,
                            legal,
                            epsilon=epsilon,
                            rng=rngs["actions"],
                        )
                        (
                            successor,
                            next_state,
                            next_legal,
                            reward,
                            terminated,
                            environment_truncated,
                            info,
                        ) = task.step(actions)
                        cutoff = counters["joint_steps"] + 1 == boundary and not (
                            terminated or environment_truncated
                        )
                        truncated = environment_truncated or cutoff
                        for name, value in zip(
                            episode,
                            (
                                observations,
                                state,
                                legal,
                                actions,
                                reward,
                                successor,
                                next_state,
                                next_legal,
                                terminated,
                                truncated,
                                counters["episodes"],
                                task.steps - 1,
                            ),
                            strict=True,
                        ):
                            episode[name].append(
                                value.copy() if isinstance(value, np.ndarray) else value
                            )
                        rewards.append(reward)
                        counters["joint_steps"] += 1
                        counters["individual_actions"] += task.num_agents
                        counters["collector_cutoffs"] += int(cutoff)
                        observations, state, legal = successor, next_state, next_legal
                        if terminated or truncated:
                            break
                    replay.add(episode)
                    episodes.append(
                        {
                            "episode": counters["episodes"],
                            "success": info["success"],
                            "transitions": episode,
                        }
                    )
                    counters["episodes"] += 1
                    # Exactly one update for each eligible real joint step, regardless of episode length.
                    eligible_updates = max(
                        0, counters["joint_steps"] - max(start_step, WARMUP_STEPS - 1)
                    )
                    for _ in range(eligible_updates):
                        batch = replay.sample(BATCH_EPISODES, rngs["replay"])
                        filled = batch["filled"]
                        live = filled & ~batch["terminated"]
                        with torch.no_grad():
                            local_next = target_utilities(
                                target_agents,
                                batch["next_observations"],
                                batch["next_legal"],
                                live,
                            )
                            if method == "independent_dqn":
                                # Each independent learner fits its own shared-reward DQN target.
                                target = (
                                    batch["rewards"][..., None] + GAMMA * local_next
                                )
                            else:
                                target = batch["rewards"].clone()
                                if live.any():
                                    # One team reward; only live rows need a successor mixer value.
                                    target[live] += GAMMA * target_mixer(
                                        local_next[live], batch["next_states"][live]
                                    )
                        action_values = agents(batch["observations"])
                        selected = action_values.gather(
                            -1, batch["actions"][..., None]
                        ).squeeze(-1)
                        if method == "independent_dqn":
                            squared_error = (selected - target).square().mean(dim=-1)
                        else:
                            team_value = mixer(selected, batch["states"])
                            squared_error = (team_value - target).square()
                        # A single masked team TD objective, or agent-mean independent objectives.
                        loss = 0.5 * (squared_error * filled).sum() / filled.sum()
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [*agents.parameters(), *mixer.parameters()], 10.0
                        )
                        optimizer.step()
                        counters["updates"] += 1
                        counters["sampled_valid_joint_transitions"] += int(filled.sum())
                        counters["sampled_padding_positions"] += int((~filled).sum())
                        if counters["updates"] % TARGET_EVERY_UPDATES == 0:
                            hard_update(target_agents, agents)
                            hard_update(target_mixer, mixer)
                            counters["target_syncs"] += 1
                        losses.append(
                            {
                                "update": counters["updates"],
                                "joint_steps": counters["joint_steps"],
                                "loss": float(loss.detach()),
                                "valid_positions": int(filled.sum()),
                                "padding_positions": int((~filled).sum()),
                            }
                        )
                checkpoint = run_dir / ("training.pth" if phase == 0 else "final.pth")
                save_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="episode",
                    rngs=rngs,
                    replay=replay,
                    extra={
                        "method": method,
                        "config": config,
                        "protocol": protocol,
                        "episodes": episodes,
                        "losses": losses,
                        "rewards": rewards,
                    },
                )
                models, optimizers, replay = new_objects(method)
                restored = load_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    boundary="episode",
                    rngs=rngs,
                    replay=replay,
                )
                agents, mixer, target_agents, target_mixer = (
                    models[name]
                    for name in ("agents", "mixer", "target_agents", "target_mixer")
                )
                optimizer = optimizers["joint"]
                agents.train()
                mixer.train()
                counters, extra = restored["counters"], restored["extra"]
                episodes, losses, rewards = (
                    extra["episodes"],
                    extra["losses"],
                    extra["rewards"],
                )
                if phase == 0:
                    updates_at_restore = counters["updates"]
            if counters["updates"] <= updates_at_restore:
                raise RuntimeError(
                    "Freshly loaded utilities/mixer must perform resumed updates."
                )
            training_seconds = perf_counter() - started
            final = evaluate(agents, seed=seed + 60000)
            scores.append([final["mean_return"]])
            successes.append([final["success_rate"]])
            usable = len(rewards) // RECORD_EVERY * RECORD_EVERY
            windows.append(
                np.asarray(rewards[:usable]).reshape(-1, RECORD_EVERY).mean(axis=1)
            )
            write_json(run_dir / "joint_episodes.json", episodes)
            write_json(run_dir / "losses.json", losses)
            write_json(
                run_dir / "evaluations.json",
                {"initial": initial, "loaded_final": final},
            )
            metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "resumed_updates": counters["updates"] - updates_at_restore,
                    "training_seconds": training_seconds,
                    "initial_return": initial["mean_return"],
                    "loaded_return": final["mean_return"],
                    "initial_success": initial["success_rate"],
                    "loaded_success": final["success_rate"],
                    "evaluation_joint_steps": sum(
                        row["joint_steps"]
                        for evaluation in (initial, final)
                        for row in evaluation["episodes"]
                    ),
                    "execution_utility_forward_calls": CooperativeReach.num_agents
                    * sum(
                        row["joint_steps"]
                        for evaluation in (initial, final)
                        for row in evaluation["episodes"]
                    ),
                    "execution_mixer_calls": 0,
                }
            )
        score_curves[method], success_curves[method], reward_curves[method] = (
            np.asarray(scores),
            np.asarray(successes),
            np.asarray(windows),
        )
    write_json(output / "run_metrics.json", metrics)
    save_report(
        output,
        score_curves,
        steps=np.array([REAL_STEPS + RESUME_STEPS]),
        xlabel="Real joint transitions before decentralized evaluation",
        ylabel="Mean team return",
        title="Independent DQN, VDN and QMIX with equal local information",
        metadata=protocol,
        name="frozen_returns",
    )
    save_report(
        output,
        success_curves,
        steps=np.array([REAL_STEPS + RESUME_STEPS]),
        xlabel="Real joint transitions before decentralized evaluation",
        ylabel="Joint-goal success rate",
        title="Loaded local utilities; mixer absent from execution",
        metadata=protocol,
        name="frozen_success",
    )
    save_report(
        output,
        reward_curves,
        steps=np.arange(1, len(next(iter(reward_curves.values()))[0]) + 1)
        * RECORD_EVERY,
        xlabel="Real joint transitions",
        ylabel=f"Team reward per transition in each {RECORD_EVERY}-step window",
        title="Real cooperative training; each shared reward counted once",
        metadata=protocol,
        name="learning",
    )
    print(
        f"Saved value decomposition: {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )
    return output


if __name__ == "__main__":
    main()
