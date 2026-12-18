"""Evaluation, curves and episode trajectories for deep RL."""

import csv
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from dl_utils.deep_rl.environments import CartPole, ContinuousCartPole, LunarLander
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root


def reset_experiment_dir(output):
    if infer_project_root().is_relative_to(output.resolve()):
        raise ValueError("The experiment output must not contain the project root.")
    reset_dir(output)


def save_experiment_curve(output, name, steps, curves, *, xlabel, ylabel, title):
    from dl_utils.plot.curves import save_curve

    save_curve(
        steps,
        curves,
        output / f"{name}.png",
        csv_path=output / f"{name}.csv",
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )


def append_update_counts(output, method, environment_steps, agent):
    """Append optimizer update counts for one trained agent."""
    counts = {
        "method": method,
        "environment_steps": environment_steps,
        "critic_batches": agent.critic_batches,
        "critic_network_updates": agent.critic_batches * len(agent.critics),
        "actor_updates": agent.actor_updates,
    }
    with (output / "updates.csv").open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(counts)


def save_policy_losses(output, actor_losses, value_losses, *, title):
    for name, losses in (("actor", actor_losses), ("value", value_losses)):
        if losses:
            label = f"{name.capitalize()} loss"
            save_experiment_curve(
                output,
                f"{name}_loss",
                range(1, len(losses) + 1),
                {label: losses},
                xlabel="Optimizer update",
                ylabel=label,
                title=f"{title} · {label}",
            )


def greedy_discrete(model):
    """Return a greedy action rule for a discrete model in evaluation mode."""
    model.eval()

    @torch.no_grad()
    def action(observation):
        # D = observation_dim, A = num_actions.
        # observation (D,) -> model input (1, D) -> per-action scores (1, A).
        # DiscreteQ outputs action values, and CategoricalActor outputs policy logits.
        # Argmax over actions gives an index (1,), extracted as a Python int.
        return int(model(torch.as_tensor(observation)[None]).argmax(dim=-1).item())

    return action


@torch.no_grad()
def evaluate_policy(env_factory, action_fn, seeds, *, gamma=1.0):
    """Evaluate complete seeded episodes in independent environments."""
    # One scalar per episode in each list.
    records = {
        name: []
        for name in (
            "returns",  # Undiscounted reward sum.
            "discounted_returns",  # Discounted return from the episode start.
            "lengths",  # Number of environment steps.
            "terminated",  # Termination flag at the last step.
            "truncated",  # Truncation flag at the last step.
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
            discounted += gamma**length * reward  # length = t, reward = R_{t+1}.
            length += 1
            if terminated or truncated:
                break
        # Match the episode statistics to the keys in insertion order.
        for name, value in zip(
            records, (total, discounted, length, terminated, truncated)
        ):
            records[name].append(value)
    # Arrays (E,) in seed order, E = number of evaluation episodes.
    return {name: np.asarray(values) for name, values in records.items()}


def evaluate_greedy_returns(factory, model, seeds):
    """Evaluate on independent starts and restore the model's training mode."""
    training = model.training
    try:
        with closing(factory()) as env:
            return evaluate_policy(lambda: env, greedy_discrete(model), seeds)[
                "returns"
            ]
    finally:
        model.train(training)


def save_cartpole_gif(
    trajectory_csv, gif_path, *, title="CartPole-v1  |  Final greedy policy"
):
    """Animate one trajectory CSV with a 1 s opening hold and 10 s of playback."""
    from pathlib import Path

    from PIL import Image, ImageDraw, ImageFont

    with Path(trajectory_csv).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(
            "A CartPole animation needs an initial state and at least one step."
        )

    width, height = 660, 246
    center, pivot_y = width // 2, 168
    scale = (center - 44) / CartPole.position_limit  # pixels per meter
    ink, pole, track = "#24384a", "#cf6a26", "#8998a3"
    background = Image.new("RGB", (width, height), "#faf9f6")
    draw = ImageDraw.Draw(background)
    title_font = ImageFont.load_default(size=19)
    font = ImageFont.load_default(size=15)
    draw.text((18, 12), title, font=title_font, fill=ink)
    draw.line((18, 197, width - 18, 197), fill=track, width=2)
    for x_m in (-CartPole.position_limit, 0, CartPole.position_limit):
        x = round(center + scale * x_m)
        draw.line((x, 197, x, 204), fill=track, width=2)
        draw.text((x, 209), f"{x_m:g} m", anchor="mt", font=font, fill=ink)

    # Select recorded states uniformly, keeping both endpoints at up to 25 fps.
    steps = len(rows) - 1
    count = min(steps, 250)
    indices = np.linspace(0, steps, count + 1).round().astype(int)
    frames = []
    for index in indices:
        row = rows[index]
        x = round(center + scale * float(row["position_m"]))
        angle = np.deg2rad(float(row["angle_deg"]))
        tip = (round(x + scale * np.sin(angle)), round(pivot_y - scale * np.cos(angle)))
        frame = background.copy()
        draw = ImageDraw.Draw(frame)
        draw.text(
            (width - 18, 16),
            f"Step {index}/{steps}   |   t = {float(row['time_s']):.2f} s",
            font=font,
            fill=ink,
            anchor="rt",
        )
        for wheel in (x - 15, x + 15):
            draw.ellipse((wheel - 6, 184, wheel + 6, 196), fill=ink)
        draw.rounded_rectangle((x - 25, pivot_y - 4, x + 25, 186), radius=4, fill=ink)
        draw.line(((x, pivot_y), tip), fill=pole, width=7)
        draw.ellipse((x - 4, pivot_y - 4, x + 4, pivot_y + 4), fill="#fac781")
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

    _save_episode_gif(frames, gif_path)


def _save_episode_gif(frames, gif_path):
    """Hold the first frame for 1 s and play the remaining frames over 10 s."""
    count = len(frames) - 1
    # GIF delays use 10 ms ticks. Their sum must stay exact after rounding.
    ticks = np.linspace(0, 1000, count + 1, dtype=int)
    durations = [1000, *(10 * np.diff(ticks)).tolist()]
    frames[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )


@dataclass(frozen=True)
class CartPoleTrajectory:
    seed: int
    observations: list[NDArray]
    actions: list[int | float]
    total_return: float
    terminated: bool
    truncated: bool


@torch.no_grad()
def record_cartpole_trajectory(env, action_fn, seed) -> CartPoleTrajectory:
    """Record the observed states and executed actions from one seeded episode."""
    observations = [env.reset(seed)]
    actions = []
    total_return = 0.0
    while True:
        action = action_fn(observations[-1])
        next_obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(np.asarray(action).item())
        observations.append(next_obs)
        total_return += reward
        if terminated or truncated:
            break
    return CartPoleTrajectory(
        seed, observations, actions, float(total_return), terminated, truncated
    )


def save_cartpole_trajectory(output, env, model, seeds, returns, *, policy_label=None):
    """Replay and export the first evaluation seed with the highest return."""
    seed = int(seeds[int(np.argmax(returns))])
    continuous = isinstance(env, ContinuousCartPole)
    action_fn = model.deterministic_action if continuous else greedy_discrete(model)
    trajectory = record_cartpole_trajectory(env, action_fn, seed)
    save_recorded_cartpole_trajectory(
        output, env, trajectory, len(seeds), policy_label=policy_label
    )


def save_recorded_cartpole_trajectory(
    output, env, trajectory: CartPoleTrajectory, episode_count, *, policy_label=None
):
    """Export the data, plot, and animation for the chosen evaluation episode."""
    from dl_utils.plot._backend import pyplot as plt

    # State k is observed before action k; the final state has no outgoing action.
    actions = trajectory.actions
    time = np.arange(len(trajectory.observations)) * env.time_step
    observations = np.asarray(trajectory.observations, dtype=float)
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
                    trajectory.seed,
                    k,
                    time[k],
                    *state,
                    None if last else actions[k],
                    last and trajectory.terminated,
                    last and trajectory.truncated,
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
    continuous = isinstance(env, ContinuousCartPole)
    if continuous:
        axes[4].set(ylim=(-1.05, 1.05), ylabel="Force / max force")
    else:
        axes[4].set(
            yticks=[0, 1],
            yticklabels=["Left", "Right"],
            ylim=(-0.2, 1.2),
            ylabel="Action",
        )
    axes[4].set(xlabel="Simulation time (s)", xlim=(0, time[-1]))
    ending = " + ".join(
        label
        for label, flag in (
            ("physical failure", trajectory.terminated),
            ("time limit", trajectory.truncated),
        )
        if flag
    )
    policy = "deterministic" if continuous else "greedy"
    episode_label = policy_label or policy
    gif_label = policy_label or f"{policy} policy"
    fig.suptitle(
        f"{env.env_id} · Best of {episode_count} final {episode_label} episodes\n"
        f"Evaluation seed {trajectory.seed} · Return {trajectory.total_return:g} · {ending}"
    )
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)
    save_cartpole_gif(
        output / "trajectory.csv",
        output / "trajectory.gif",
        title=f"{env.env_id}  |  Final {gif_label}",
    )


def save_lander_trajectory(output, env, actor, seeds, returns):
    """Replay the highest-return greedy evaluation seed with RGB rendering."""
    from PIL import Image

    from dl_utils.plot._backend import pyplot as plt

    seed = int(seeds[int(np.argmax(returns))])
    greedy = greedy_discrete(actor)
    actions, scores, frames = [], [0.0], []
    with closing(LunarLander(env.max_episode_steps, render_mode="rgb_array")) as replay:
        states = [replay.reset(seed)]
        # Bound the number of buffered frames even for time-limit episodes.
        stride = (replay.max_episode_steps + 249) // 250

        def capture():
            frame = Image.fromarray(replay.render())
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

        capture()
        while True:
            action = greedy(states[-1])
            state, reward, terminated, truncated, _ = replay.step(action)
            states.append(state)
            actions.append(action)
            scores.append(scores[-1] + float(reward))
            if len(actions) % stride == 0 or terminated or truncated:
                capture()
            if terminated or truncated:
                break

    time = np.arange(len(states)) * env.time_step
    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "seed",
                "step",
                "time_s",
                "x",
                "y",
                "vx",
                "vy",
                "angle_rad",
                "angular_velocity",
                "left_contact",
                "right_contact",
                "action",
                "cumulative_return",
                "terminated",
                "truncated",
            )
        )
        for k, state in enumerate(states):
            last = k == len(actions)
            writer.writerow(
                (
                    seed,
                    k,
                    time[k],
                    *state,
                    None if last else actions[k],
                    scores[k],
                    last and terminated,
                    last and truncated,
                )
            )

    # LunarLander reports scaled coordinates and velocities in observation units.
    fig, axes = plt.subplots(6, sharex=True, figsize=(9, 9), layout="constrained")
    observations = np.asarray(states)
    for i, (ylabel, labels) in enumerate(
        (
            ("Position", ("x", "y")),
            ("Velocity", ("vx", "vy")),
            ("Rotation", ("Angle (rad)", "Scaled angular velocity")),
            ("Leg contact", ("Left", "Right")),
        )
    ):
        axes[i].plot(time, observations[:, 2 * i : 2 * i + 2], label=labels)
        axes[i].set_ylabel(ylabel)
        axes[i].legend(loc="upper right", ncols=2)
    axes[4].stairs(actions, time, baseline=None)
    axes[4].set(
        yticks=range(4), yticklabels=["Off", "Left", "Main", "Right"], ylabel="Engine"
    )
    axes[5].plot(time, scores)
    axes[5].set(ylabel="Return", xlabel="Simulation time (s)", xlim=(0, time[-1]))
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle(
        f"{env.env_id} · Best of {len(returns)} final greedy episodes\n"
        f"Evaluation seed {seed} · Return {scores[-1]:.2f}"
    )
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)
    _save_episode_gif(frames, output / "trajectory.gif")
