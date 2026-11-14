"""MBPO record schemas, checkpoint extras and rendering, without learner loops.

Callers own all budgets, paths, random streams, model/replay construction and
save/load boundaries. Checkpoint keys and NumPy/Torch generator representations
remain compatible with the original entry's plain dictionaries.
"""

from pathlib import Path

import numpy as np

from dl_utils.training.experiment_reporting import save_report, write_json

COUNTERS = (
    "real_steps",
    "episodes",
    "updates",
    "actor_updates",
    "temperature_updates",
    "target_updates",
    "model_refits",
    "model_updates",
    "model_samples",
    "model_forward_calls",
    "synthetic_transitions",
    "model_pool_clears",
    "real_training_samples",
    "model_training_samples",
    "maximum_sampled_model_age",
    "collector_cutoffs",
)
REAL_FIELDS = (
    "obs",
    "actions",
    "rewards",
    "next_obs",
    "terminated",
    "truncated",
    "episode_ids",
    "environment_truncated",
    "collector_cutoff",
)
MODEL_FIELDS = (
    "obs",
    "actions",
    "rewards",
    "next_obs",
    "terminated",
    "truncated",
    "origin_index",
    "depth",
    "real_step",
    "generation",
    "member",
)


def initial_records():
    """Only zero counters and empty record columns; no experiment configuration."""
    return (
        dict.fromkeys(COUNTERS, 0),
        {name: [] for name in REAL_FIELDS},
        {name: [] for name in MODEL_FIELDS},
    )


def append_transition(columns, values):
    """Copy mutable transition vectors exactly once, preserving column order."""
    for name, value in zip(columns, values, strict=True):
        columns[name].append(value.copy() if isinstance(value, np.ndarray) else value)


def append_model_batch(
    pool,
    columns,
    states,
    actions,
    rewards,
    successors,
    terminated,
    truncated,
    origins,
    members,
    *,
    real_step,
    depth,
):
    """Store caller-computed branch labels; never infer termination or rollout length."""
    for index in range(len(states)):
        transition = (
            states[index].numpy(),
            actions[index].numpy(),
            float(rewards[index]),
            successors[index].numpy(),
            bool(terminated[index]),
            bool(truncated[index]),
        )
        origin = int(origins[index])
        pool.add(*transition, real_step=real_step, origin_index=origin, depth=depth)
        append_transition(
            columns,
            (
                *transition,
                origin,
                depth,
                real_step,
                pool.generation,
                int(members[index]),
            ),
        )


def source_files(entry_path: Path, project_root: Path):
    """Capture the entry and its direct record/algorithm dependencies at supplied paths."""
    return [
        entry_path.resolve().relative_to(project_root),
        Path("dl_utils/model_based_rl/ensemble.py"),
        Path("dl_utils/model_based_rl/mbpo.py"),
        Path("dl_utils/model_based_rl/mbpo_records.py"),
        *[
            Path(f"dl_utils/deep_rl/{name}.py")
            for name in (
                "environments",
                "networks",
                "targets",
                "replay",
                "evaluation",
                "checkpointing",
                "goal_env",
                "recurrent",
            )
        ],
        Path("dl_utils/training/experiment_reporting.py"),
    ]


def pack_extra(
    config,
    branch_length,
    model_pool,
    real_data,
    synthetic,
    diagnostics,
    losses,
    bootstrap_indices,
    generators,
):
    """Use the existing checkpoint schema, including empty float64 model logs."""
    return {
        "config": config,
        "branch_length": branch_length,
        "model_pool": model_pool.state_dict(),
        "real_data": {name: np.asarray(value) for name, value in real_data.items()},
        "synthetic": {name: np.asarray(value) for name, value in synthetic.items()},
        "diagnostics": diagnostics,
        "losses": losses,
        "bootstrap_indices": bootstrap_indices,
        "generators": {
            name: generator.get_state() for name, generator in generators.items()
        },
        "resume": "new explicit seeded episode after collector cutoff; all optimizer/pool/model/RNG state restored",
    }


def restore_extra(state, model_pool, generators):
    """Restore original extras; list(array) retains NumPy row/scalar dtypes."""
    extra = state["extra"]
    model_pool.load_state_dict(extra["model_pool"])
    real_data = {name: list(array) for name, array in extra["real_data"].items()}
    synthetic = {name: list(array) for name, array in extra["synthetic"].items()}
    records = (
        real_data,
        synthetic,
        extra["diagnostics"],
        extra["losses"],
        extra["bootstrap_indices"],
    )
    for name, value in extra["generators"].items():
        generators[name].set_state(value)
    return state["counters"], records


def export_run(
    run_dir: Path,
    *,
    seed,
    branch_length,
    counters,
    records,
    evaluations,
    restored_updates,
    training_seconds,
    record_every,
):
    """Render already computed records; never evaluate or update a policy."""
    real_data, synthetic, diagnostics, losses, _ = records
    initial, final, expert = evaluations
    updates_at_restore, model_updates_at_restore = restored_updates
    np.savez_compressed(
        run_dir / "real_transitions.npz",
        allow_pickle=False,
        **{name: np.asarray(value) for name, value in real_data.items()},
    )
    np.savez_compressed(
        run_dir / "model_transitions.npz",
        allow_pickle=False,
        **{name: np.asarray(value) for name, value in synthetic.items()},
    )
    write_json(run_dir / "model_diagnostics.json", diagnostics)
    write_json(run_dir / "losses.json", losses)
    write_json(
        run_dir / "evaluations.json",
        {"initial": initial, "loaded_final": final, "expert_reference": expert},
    )
    score = float(final["returns"].mean())
    rewards = np.asarray(real_data["rewards"])
    windows = (
        rewards[: len(rewards) // record_every * record_every]
        .reshape(-1, record_every)
        .mean(axis=1)
    )
    metric = {
        "seed": seed,
        "branch_length": branch_length,
        **counters,
        "resumed_sac_updates": counters["updates"] - updates_at_restore,
        "resumed_model_updates": counters["model_updates"] - model_updates_at_restore,
        "training_seconds": training_seconds,
        "initial_mean_return": float(initial["returns"].mean()),
        "loaded_final_mean_return": score,
        "expert_reference_mean_return": float(expert["returns"].mean()),
        "evaluation_real_steps": int(
            initial["lengths"].sum() + final["lengths"].sum() + expert["lengths"].sum()
        ),
        "final_validation": diagnostics[-1] if diagnostics else None,
    }
    return score, windows, metric


def save_comparison(
    output: Path,
    metrics,
    score_curves,
    reward_curves,
    *,
    final_step,
    record_every,
    real_fraction,
):
    """Render caller-selected budgets and curves with the existing filenames."""
    write_json(output / "run_metrics.json", metrics)
    protocol = {
        "comparison": "same real interactions and one SAC update per real step after shared warmup",
        "model_training_extra_cost": True,
        "model_rollout": "fresh real roots; sampled member each model step; known physical reward/end rule",
        "model_pool": "clear at each model refit; sampled age < refit_every",
        "real_fraction_when_model_enabled": real_fraction,
        "branch_cutoff": "external sampling cutoff; preserve bootstrap through it",
        "selection": "last fixed real budget; deterministic actor mean for independent real evaluation",
    }
    save_report(
        output,
        score_curves,
        steps=np.array([final_step]),
        xlabel="Real training steps before frozen evaluation",
        ylabel="Mean independent real return",
        title="MBPO short branches versus equal-budget no-model SAC",
        metadata=protocol,
        name="frozen_returns",
    )
    save_report(
        output,
        reward_curves,
        steps=np.arange(1, len(next(iter(reward_curves.values()))[0]) + 1)
        * record_every,
        xlabel="Real training steps",
        ylabel=f"Mean reward in each {record_every}-step window",
        title="Real interaction rewards; model rewards excluded",
        metadata=protocol,
        name="training_rewards",
    )
