"""Shared checkpoint I/O and independent policy evaluation."""

import csv

import numpy as np
import torch

from dl_utils.training.checkpoints import (
    atomic_torch_save,
    load_training_checkpoint,
    make_training_checkpoint,
)


def _checkpoint_metadata(boundary):
    return {
        "boundary": boundary,
        "environment_state_saved": False,
        "resume_semantics": "Reset a new explicitly seeded episode; no arbitrary-step environment continuation.",
    }


def save_checkpoint(
    path, *, models, optimizers, counters, boundary, rngs=None, extra=None
):
    """Save training state at an explicit episode or update boundary."""
    training_state = {
        "counters": dict(counters),
        "rngs": {name: rng.bit_generator.state for name, rng in (rngs or {}).items()},
        "extra": extra or {},
    }
    payload = make_training_checkpoint(
        epoch=max(1, counters.get("updates", counters.get("episodes", 1))),
        models=models,
        optimizers=optimizers,
        training_state=training_state,
        metadata=_checkpoint_metadata(boundary),
    )
    return atomic_torch_save(payload, path)


def load_checkpoint(path, *, models, optimizers, boundary, rngs=None):
    """Restore models, optimizers, counters, and optional sampling state."""
    checkpoint = load_training_checkpoint(
        path,
        models=models,
        optimizers=optimizers,
        expected_metadata=_checkpoint_metadata(boundary),
    )
    state = checkpoint["training_state"]
    for name, rng in (rngs or {}).items():
        rng.bit_generator.state = state["rngs"][name]
    return state


def greedy_discrete(model):
    """Return a greedy action rule for a discrete model in evaluation mode."""
    model.eval()

    @torch.no_grad()
    def action(observation):
        # D = observation_dim, A = num_actions.
        # observation (D,) -> model input (1, D) -> action scores (1, A).
        # Argmax over actions gives an index (1,), extracted as a Python int.
        return int(model(torch.as_tensor(observation)[None]).argmax(dim=-1).item())

    return action


@torch.no_grad()
def evaluate_policy(env_factory, action_fn, seeds, *, gamma=1.0):
    """Evaluate complete seeded episodes in independent environments."""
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


def save_cartpole_trajectory(output, env, model, seeds, returns):
    """Plot and export the greedy CartPole episode closest to the median return."""
    from dl_utils.plot._backend import pyplot as plt

    nearest = int(np.argmin(np.abs(np.asarray(returns) - np.median(returns))))
    seed = int(seeds[nearest])
    action_fn = greedy_discrete(model)
    states = [env.reset(seed)]
    actions = []
    while True:
        action = action_fn(states[-1])
        successor, _, terminated, truncated, _ = env.step(action)
        actions.append(action)
        states.append(successor)
        if terminated or truncated:
            break

    # State k is observed before action k; the final state has no outgoing action.
    time = np.arange(len(states)) * env.time_step
    observations = np.asarray(states, dtype=float)
    observations[:, 2:] = np.rad2deg(observations[:, 2:])
    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "seed",
                "step",
                "time_s",
                "position_m",
                "velocity_m_s",
                "angle_deg",
                "angular_velocity_deg_s",
                "action",
                "terminated",
                "truncated",
            )
        )
        for k, state in enumerate(observations):
            last = k == len(actions)
            writer.writerow(
                (
                    seed,
                    k,
                    time[k],
                    *state,
                    None if last else actions[k],
                    last and terminated,
                    last and truncated,
                )
            )

    fig, axes = plt.subplots(
        5,
        sharex=True,
        figsize=(9, 8),
        layout="constrained",
        height_ratios=[1, 1, 1, 1, 0.5],
    )
    labels = (
        "Cart position (m)",
        "Cart velocity (m/s)",
        "Pole angle (°)",
        "Angular velocity (°/s)",
    )
    for axis, values, label in zip(axes[:4], observations.T, labels, strict=True):
        axis.plot(time, values)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    for axis, limit in (
        (axes[0], env.position_limit),
        (axes[2], np.rad2deg(env.angle_limit)),
    ):
        for boundary in (-limit, limit):
            axis.axhline(boundary, color="tab:red", linestyle="--", linewidth=0.8)
    axes[2].axhline(0, color="0.4", linewidth=0.8)
    axes[4].stairs(actions, time, baseline=None, linewidth=1)
    axes[4].set(
        yticks=[0, 1],
        yticklabels=["Left", "Right"],
        ylim=(-0.2, 1.2),
        ylabel="Action",
        xlabel="Simulation time (s)",
        xlim=(0, time[-1]),
    )
    ending = " + ".join(
        label
        for label, flag in (("physical failure", terminated), ("time limit", truncated))
        if flag
    )
    fig.suptitle(
        f"CartPole-v1 · Final greedy policy\nEvaluation seed {seed} · Return {len(actions)} · {ending}"
    )
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)
