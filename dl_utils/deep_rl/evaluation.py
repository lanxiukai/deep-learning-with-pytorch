"""Independent environment evaluation of an explicitly supplied action rule."""

import time

import numpy as np
import torch

from dl_utils.deep_rl.environments import CueMemory
from dl_utils.deep_rl.goal_env import GoalReach
from dl_utils.deep_rl.recurrent import RecurrentQ
from dl_utils.training.experiment_reporting import save_report, write_json


def greedy_discrete(model):
    model.eval()

    @torch.no_grad()
    def action(observation):
        return int(model(torch.as_tensor(observation)[None]).argmax(dim=-1).item())

    return action


def deterministic_continuous(model, *, gaussian=False):
    model.eval()

    @torch.no_grad()
    def action(observation):
        tensor = torch.as_tensor(observation)[None]
        output = (
            model.sample(tensor, deterministic=True)[0] if gaussian else model(tensor)
        )
        return output[0].numpy()

    return action


@torch.no_grad()
def evaluate_policy(env_factory, action_fn, seeds, *, gamma=1.0):
    records = {
        name: []
        for name in (
            "returns",
            "discounted_returns",
            "lengths",
            "terminated",
            "truncated",
        )
    }
    for seed in seeds:
        env = env_factory()
        observation = env.reset(int(seed))
        total, discounted, length = 0.0, 0.0, 0
        while True:
            action = action_fn(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += reward
            discounted += gamma**length * reward
            length += 1
            if terminated or truncated:
                break
        for name, value in zip(
            records, (total, discounted, length, terminated, truncated)
        ):
            records[name].append(value)
    return {name: np.asarray(values) for name, values in records.items()}


def evaluate_goal_policy(actor, *, task, seeds):
    """Evaluate the supplied actor on fresh original goals at explicit seeds."""
    actor.eval()
    records = {
        key: []
        for key in (
            "returns",
            "ever_success",
            "final_success",
            "final_distance",
            "lengths",
            "goals",
            "initial_states",
            "terminated",
            "truncated",
        )
    }
    for seed in seeds:
        env = GoalReach(task)
        observation = env.reset(int(seed))
        original_goal, initial_state = env.desired_goal.copy(), env.state.copy()
        score, ever, ended, length, success, terminated, truncated = (
            0.0,
            False,
            False,
            0,
            False,
            False,
            False,
        )
        while not ended:
            with torch.no_grad():
                action = actor(torch.as_tensor(observation)[None])[0].numpy()
            observation, reward, terminated, truncated, info = env.step(action)
            if not np.array_equal(env.desired_goal, original_goal):
                raise AssertionError("Evaluation changed its original requested goal.")
            success = info["success"]
            score += reward
            ever = ever or success
            length += 1
            ended = terminated or truncated
        for key, value in (
            ("returns", score),
            ("ever_success", ever),
            ("final_success", success),
            ("final_distance", abs(float(env.state[0] - original_goal[0]))),
            ("lengths", length),
            ("goals", original_goal.tolist()),
            ("initial_states", initial_state.tolist()),
            ("terminated", terminated),
            ("truncated", truncated),
        ):
            records[key].append(value)
    actor.train()
    return {
        **records,
        "mean_return": float(np.mean(records["returns"])),
        "ever_success_rate": float(np.mean(records["ever_success"])),
        "final_success_rate": float(np.mean(records["final_success"])),
        "environment_steps": sum(records["lengths"]),
    }


@torch.no_grad()
def evaluate_cue_policy(
    model, method, *, delay, seeds, reset_memory=False, oracle=False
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
    for pair, seed in enumerate(seeds):
        paired_observations = []
        for cue in (0, 1):
            env = CueMemory(delay)
            observation = env.reset(int(seed))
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


def save_goal_run_records(
    directory, *, restored, evaluations, history, training_episodes
):
    """Write supplied per-run goal records; choose no data or update budgets."""
    from dl_utils.plot.curves import save_loss_panels

    write_json(directory / "loaded_evaluation.json", restored)
    write_json(directory / "evaluations.json", evaluations)
    write_json(directory / "updates.json", history)
    write_json(directory / "training_episodes.json", training_episodes)
    save_loss_panels(
        [row["update"] for row in history],
        {"TD3 critics": {"critic_loss": [row["critic_loss"] for row in history]}},
        directory / "critic_loss.png",
        xlabel="Critic gradient updates",
    )


def save_goal_comparison(
    output, curves, *, steps, seeds, goal_bounds, summaries, experiment_started
):
    """Export supplied comparison records without choosing an experiment budget."""
    for metric, values in curves.items():
        save_report(
            output,
            {method: np.asarray(runs) for method, runs in values.items()},
            steps=steps,
            xlabel="Real training transitions",
            ylabel=metric.replace("_", " "),
            title="Original-goal TD3 versus TD3 + HER",
            name=metric,
            metadata={
                "independent_training_seeds": seeds,
                "task_goal_distribution": list(goal_bounds),
                "evaluation": "Original requested goals only; success never terminates",
            },
        )
    write_json(
        output / "results.json",
        {
            "status": "complete",
            "runs": summaries,
            "wall_seconds": time.perf_counter() - experiment_started,
            "scope": "Fixed CPU teaching comparison, not paper-scale reproduction",
        },
    )
