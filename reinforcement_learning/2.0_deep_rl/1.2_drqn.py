"""Observation-only DRQN versus current-observation DQN on delayed cue memory.

Input: unmodified CueMemory episodes; neither model receives previous actions,
rewards, hidden cue or future observations. Output: whole-episode replay,
recovery/checkpoints, raw paired evaluations, real costs and plots. CPU only.
Theory: 7.3g (Optional), (1.2),(2.1),(3.1)-(3.3), ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc.
Full-episode BPTT starts at actual reset, with no cached or random hidden state.
"""

import time
from pathlib import Path

import numpy as np
import torch

from dl_utils.classical_rl.reporting import create_run, save_report, write_json
from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.deep_rl.recurrent import (
    EpisodeSequenceReplay,
    RecurrentQ,
    masked_td_loss,
    required_observations,
    sequence_td_targets,
)
from dl_utils.deep_rl.targets import hard_update, make_target
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.model_based_rl.dreamer_env import CueMemory

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/deep_rl/drqn"
THEORY_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"
METHODS = ("observation_dqn", "drqn")
SEEDS = (0, 1)
DELAY = 4
NUM_EPISODES = 400
AUTO_RESTORE_EPISODE = 200
HIDDEN_DIM = 64
GAMMA = 0.98
LEARNING_RATE = 1e-3
BATCH_EPISODES = 16
WARMUP_EPISODES = 32
REPLAY_CAPACITY_EPISODES = 600
UPDATES_PER_EPISODE = 2
TARGET_INTERVAL = 100
EPSILON_DECAY_EPISODES = 300
EVALUATE_EVERY_EPISODES = 100
EVALUATION_PAIRS = 64


def new_objects(method):
    online = (
        RecurrentQ(4, 2, HIDDEN_DIM)
        if method == "drqn"
        else DiscreteQ(4, 2, HIDDEN_DIM)
    )
    return (
        online,
        make_target(online),
        torch.optim.Adam(online.parameters(), lr=LEARNING_RATE),
        EpisodeSequenceReplay(REPLAY_CAPACITY_EPISODES, 4, 2),
    )


@torch.no_grad()
def paired_evaluation(
    model, method, seed, *, phase=0, reset_memory=False, oracle=False
):
    """Opposite cues share identical future noise; oracle is a history diagnostic.

    Cue assignment is an evaluator-only environment intervention. The network
    sees only the consistent observation. Training uses natural seeded resets.
    Oracle retains the INITIAL cue observation; it is not a trained baseline.
    """
    if model is not None:
        model.eval()
    records = {
        name: []
        for name in (
            "returns",
            "successes",
            "lengths",
            "actions",
            "observations",
            "cues",
            "pair_ids",
        )
    }
    for pair in range(EVALUATION_PAIRS):
        paired_observations = []
        for cue in (0, 1):
            env = CueMemory(DELAY)
            observation = env.reset(20_000_000 + seed * 100000 + phase * 1000 + pair)
            # reset() has consumed the same cue/noise draws for both members.
            # Changing this hidden bit does not change later observation noise.
            env.cue = cue
            observation[0] = 2 * cue - 1
            remembered_initial_cue = int(observation[0] > 0)
            state = None
            if method == "drqn" and not oracle:
                assert isinstance(model, RecurrentQ)
                state = model.initial(1)
            score, ended, success = 0.0, False, False
            observations, actions = [observation.copy()], []
            while not ended:
                if oracle:
                    action = remembered_initial_cue
                elif method == "drqn":
                    assert isinstance(model, RecurrentQ)
                    assert state is not None
                    if reset_memory:
                        state = model.initial(1)
                    values, state = model.step(
                        torch.as_tensor(observation)[None], state
                    )
                    action = int(values.argmax(-1).item())
                else:
                    assert model is not None
                    action = int(
                        model(torch.as_tensor(observation)[None]).argmax(-1).item()
                    )
                observation, reward, terminated, truncated, info = env.step(action)
                score += reward
                success = info["success"]
                actions.append(action)
                observations.append(observation.copy())
                ended = terminated or truncated
            for name, value in (
                ("returns", score),
                ("successes", success),
                ("lengths", len(actions)),
                ("actions", actions),
                ("observations", observations),
                ("cues", cue),
                ("pair_ids", pair),
            ):
                records[name].append(value)
            paired_observations.append(np.asarray(observations))
        np.testing.assert_array_equal(
            paired_observations[0][1:], paired_observations[1][1:]
        )
    if model is not None:
        model.train()
    return {
        **{name: np.asarray(value) for name, value in records.items()},
        "success_rate": float(np.mean(records["successes"])),
        "mean_return": float(np.mean(records["returns"])),
        "environment_steps": sum(records["lengths"]),
    }


def main():
    if (
        not SEEDS
        or not BATCH_EPISODES <= WARMUP_EPISODES < AUTO_RESTORE_EPISODE < NUM_EPISODES
    ):
        raise ValueError(
            "Require seeds, episode warmup and an intermediate episode restore."
        )
    if (
        min(
            UPDATES_PER_EPISODE,
            TARGET_INTERVAL,
            EVALUATE_EVERY_EPISODES,
            EVALUATION_PAIRS,
        )
        < 1
        or NUM_EPISODES % EVALUATE_EVERY_EPISODES
    ):
        raise ValueError(
            "Use positive learner/evaluation intervals and aligned fixed episode budgets."
        )
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.3g (Optional), equations1.2,2.1,3.1-3.3",
            "methods": METHODS,
            "seeds": SEEDS,
            "task": "Existing CueMemory: cue only at reset, intermediate actions do not affect observations/dynamics, terminal reward +1/-1",
            "delay": DELAY,
            "num_episodes": NUM_EPISODES,
            "restore_episode": AUTO_RESTORE_EPISODE,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "lr": LEARNING_RATE,
            "batch_episodes": BATCH_EPISODES,
            "warmup_episodes": WARMUP_EPISODES,
            "replay_capacity_episodes": REPLAY_CAPACITY_EPISODES,
            "updates_per_episode": UPDATES_PER_EPISODE,
            "target_interval_learner_updates": TARGET_INTERVAL,
            "epsilon": f"1 to .1 over {EPSILON_DECAY_EPISODES} collected episodes",
            "evaluation_pairs": EVALUATION_PAIRS,
            "sequence": "Uniform whole-episode sampling with replacement, valid transition mean; full BPTT from real reset; burn_in=0; no midsequence starts",
            "network_input": "Observation only; no previous action/reward or hidden cue; recurrent hidden/cell always starts at zero at reset",
            "target": "DQN max over fixed action set, current/target separately reconstruct all raw observation history",
            "collection": "Behavior parameters fixed throughout each episode; ingest each new observation once even during exploration",
            "evaluation": "Paired opposite cues conditioned after seeded reset, identical future observations; reset-memory intervention and extra-history oracle diagnostic",
            "seed_recipe": "torch=seed; behavior=seed+2100; replay=seed+2200; train resets=seed*100000+episode; paired eval=20000000+100000*seed+1000*phase+pair",
            "not_implemented": [
                "Midsequence burn-in windows",
                "Cached actor hidden states",
                "R2D2",
                "Distributional recurrent combination",
            ],
            "torch": str(torch.__version__),
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            *[
                Path(f"dl_utils/deep_rl/{name}.py")
                for name in ("recurrent", "networks", "targets", "checkpointing")
            ],
            Path("dl_utils/model_based_rl/dreamer_env.py"),
            Path("dl_utils/classical_rl/reporting.py"),
            Path("dl_utils/training/checkpoints.py"),
            Path("dl_utils/runtime/randomness.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    curves, scores, records = (
        {method: [] for method in METHODS},
        {method: [] for method in METHODS},
        [],
    )
    reset_scores, oracle_scores = [], []
    for method in METHODS:
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            online, target, optimizer, replay = new_objects(method)
            parameters = sum(parameter.numel() for parameter in online.parameters())
            rngs = {
                "behavior": np.random.default_rng(seed + 2100),
                "replay": np.random.default_rng(seed + 2200),
            }
            initial = paired_evaluation(online, method, seed)
            counters = {
                "episodes": 0,
                "environment_steps": 0,
                "updates": 0,
                "resumed_updates": 0,
                "target_copies": 0,
                "valid_loss_rows": 0,
                "evaluation_steps": initial["environment_steps"],
            }
            eval_records = [{"episodes": 0, **initial}]
            losses, returns = [], []
            directory = output / f"{method}-seed-{seed}"
            directory.mkdir()
            while counters["episodes"] < NUM_EPISODES:
                env = CueMemory(DELAY)
                observation = env.reset(seed * 100000 + counters["episodes"])
                hidden = None
                if method == "drqn":
                    assert isinstance(online, RecurrentQ)
                    hidden = online.initial(1)
                observations, actions, rewards, terminals, truncations = (
                    [observation.copy()],
                    [],
                    [],
                    [],
                    [],
                )
                ended = False
                epsilon = max(
                    0.1, 1 - 0.9 * counters["episodes"] / EPSILON_DECAY_EPISODES
                )
                while not ended:
                    # Update recurrent state for every observation, including
                    # exploratory steps; learner parameters stay fixed here.
                    with torch.no_grad():
                        if method == "drqn":
                            assert isinstance(online, RecurrentQ)
                            assert hidden is not None
                            values, hidden = online.step(
                                torch.as_tensor(observation)[None], hidden
                            )
                        else:
                            values = online(torch.as_tensor(observation)[None])
                    action = (
                        int(rngs["behavior"].integers(2))
                        if rngs["behavior"].random() < epsilon
                        else int(values.argmax(-1).item())
                    )
                    observation, reward, terminated, truncated, _ = env.step(action)
                    observations.append(observation.copy())
                    actions.append(action)
                    rewards.append(reward)
                    terminals.append(terminated)
                    truncations.append(truncated)
                    counters["environment_steps"] += 1
                    ended = terminated or truncated
                replay.add(observations, actions, rewards, terminals, truncations)
                counters["episodes"] += 1
                returns.append(sum(rewards))
                if len(replay) >= WARMUP_EPISODES:
                    for _ in range(UPDATES_PER_EPISODE):
                        batch = replay.sample(BATCH_EPISODES, rngs["replay"])
                        needed = required_observations(batch)
                        if method == "drqn":
                            # Separate zero-initialized recurrent histories;
                            # no online hidden state is passed to the target head.
                            current_values, _ = online(
                                batch["observations"], batch["is_first"], needed
                            )
                            with torch.no_grad():
                                target_values, _ = target(
                                    batch["observations"], batch["is_first"], needed
                                )
                        else:
                            safe_observations = torch.where(
                                needed[..., None],
                                batch["observations"],
                                torch.zeros_like(batch["observations"]),
                            )
                            current_values = online(safe_observations)
                            with torch.no_grad():
                                target_values = target(safe_observations)
                        labels = sequence_td_targets(
                            target_values[:, 1:],
                            batch["rewards"],
                            batch["terminated"],
                            batch["loss_mask"],
                            GAMMA,
                        )
                        prediction = (
                            current_values[:, :-1]
                            .gather(-1, batch["actions"][..., None])
                            .squeeze(-1)
                        )
                        loss = masked_td_loss(prediction, labels, batch["loss_mask"])
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                        optimizer.step()
                        counters["updates"] += 1
                        counters["resumed_updates"] += int(
                            counters["episodes"] > AUTO_RESTORE_EPISODE
                        )
                        counters["valid_loss_rows"] += int(batch["loss_mask"].sum())
                        if counters["updates"] % TARGET_INTERVAL == 0:
                            hard_update(target, online)
                            counters["target_copies"] += 1
                        losses.append(float(loss.detach()))
                if counters["episodes"] == AUTO_RESTORE_EPISODE:
                    save_checkpoint(
                        directory / "training.pth",
                        models={"online": online, "target": target},
                        optimizers={"q": optimizer},
                        counters=counters,
                        boundary="episode",
                        rngs=rngs,
                        replay=replay,
                        extra={
                            "losses": losses,
                            "returns": returns,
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
                        boundary="episode",
                        rngs=rngs,
                        replay=replay,
                    )
                    counters = state["counters"]
                    losses, returns, eval_records = [
                        state["extra"][name]
                        for name in ("losses", "returns", "evaluations")
                    ]
                if counters["episodes"] % EVALUATE_EVERY_EPISODES == 0:
                    result = paired_evaluation(online, method, seed)
                    counters["evaluation_steps"] += result["environment_steps"]
                    eval_records.append({"episodes": counters["episodes"], **result})
            save_checkpoint(
                directory / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                counters=counters,
                boundary="episode",
                rngs=rngs,
                replay=replay,
                extra={
                    "losses": losses,
                    "returns": returns,
                    "evaluations": eval_records,
                    "method": method,
                    "seed": seed,
                },
            )
            reference = paired_evaluation(online, method, seed, phase=1)
            online, target, optimizer, replay = new_objects(method)
            load_checkpoint(
                directory / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                boundary="episode",
                rngs=rngs,
                replay=replay,
            )
            final = paired_evaluation(online, method, seed, phase=1)
            for key in final:
                np.testing.assert_array_equal(final[key], reference[key])
            oracle = paired_evaluation(None, method, seed, phase=1, oracle=True)
            counters["evaluation_steps"] += (
                final["environment_steps"]
                + reference["environment_steps"]
                + oracle["environment_steps"]
            )
            if method == "drqn":
                reset = paired_evaluation(
                    online, method, seed, phase=1, reset_memory=True
                )
                if reset["success_rate"] != 0.5:
                    raise AssertionError(
                        "Current-observation memory-reset policy broke the paired information bound."
                    )
                counters["evaluation_steps"] += reset["environment_steps"]
                reset_scores.append([reset["success_rate"]])
                np.savez_compressed(
                    directory / "reset_memory.npz", allow_pickle=False, **reset
                )
            elif final["success_rate"] != 0.5:
                raise AssertionError(
                    "Observation-only DQN broke the paired information bound."
                )
            if oracle["success_rate"] != 1.0:
                raise AssertionError("Initial-cue oracle failed task validation.")
            if method == METHODS[0]:
                oracle_scores.append([oracle["success_rate"]])
            np.savez_compressed(
                directory / "loaded_evaluation.npz", allow_pickle=False, **final
            )
            np.savez_compressed(
                directory / "oracle_diagnostic.npz", allow_pickle=False, **oracle
            )
            np.savez_compressed(
                directory / "training_records.npz",
                allow_pickle=False,
                losses=losses,
                episode_returns=returns,
            )
            write_json(directory / "evaluations.json", eval_records)
            curves[method].append([result["success_rate"] for result in eval_records])
            scores[method].append([final["success_rate"]])
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "parameters": parameters,
                    "initial_success": initial["success_rate"],
                    "loaded_success": final["success_rate"],
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {method: np.asarray(values) for method, values in curves.items()},
        steps=np.arange(0, NUM_EPISODES + 1, EVALUATE_EVERY_EPISODES),
        xlabel="Complete training episodes",
        ylabel="Paired independent real-task success",
        title="Current observation versus learned recurrent history",
        name="learning",
    )
    save_report(
        output,
        {
            **{method: np.asarray(values) for method, values in scores.items()},
            "drqn_reset_memory": np.asarray(reset_scores),
            "oracle_extra_history_diagnostic": np.asarray(oracle_scores),
        },
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Paired real-task success",
        title="Memory interventions and extra-history oracle diagnostic",
        name="evaluation",
    )
    parameter_counts = {record["method"]: record["parameters"] for record in records}
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "records": records,
            "parameter_counts": parameter_counts,
            "history": "Full-episode BPTT from real reset, no midsequence burn-in or cached hidden state; current and target reconstruct separately",
            "boundaries": "Termination disables bootstrap; truncation keeps final successor history but resets next episode; padding only masks loss rows",
            "diagnostics": "Paired future observations identical; reset-memory and observation-only policy ceilings .5; oracle remembers extra initial-cue history, not a trained baseline",
            "interpretation": "No R2D2/distributed, distributional or general POMDP performance claim",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
