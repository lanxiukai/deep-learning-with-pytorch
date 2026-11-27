"""Train and report one-step control methods on the cliff-walking task."""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.classical_rl.temporal_difference import run_tabular_control
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json


def run_cliff_control(
    output_dir,
    *,
    title,
    method_ids,
    fixed_targets,
    rows,
    cols,
    num_runs,
    num_episodes,
    max_episode_steps,
    alpha,
    gamma,
    epsilon,
    seed,
    evaluation_episodes,
    evaluation_max_steps,
):
    """Write training and independent greedy evaluation results for the selected methods."""
    mdp = cliff_walking(rows, cols)
    output = create_run(
        output_dir,
        {
            "task": "cliff_walking",
            "rows": rows,
            "cols": cols,
            "cliff_semantics": "Cliff contact costs 100 and play continues from the start. Other steps cost 1.",
            "num_runs": num_runs,
            "num_episodes": num_episodes,
            "max_episode_steps": max_episode_steps,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "budget_comparison": "Runs share episode caps and record actual environment steps.",
            "evaluation_episodes": evaluation_episodes,
            "evaluation_max_steps": evaluation_max_steps,
            "seed_recipe": {
                "entropy": seed,
                "method_ids": method_ids,
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        project_root=infer_project_root(),
    )
    write_json(output / "fixed_targets.json", fixed_targets)
    with tqdm(total=num_runs * len(method_ids), desc=title, unit="run") as progress:
        (
            returns,
            lengths,
            truncations,
            last_states,
            evaluation,
            eval_truncated,
            tables,
            seeds,
        ) = run_tabular_control(
            mdp,
            base_seed=seed,
            method_ids=method_ids,
            alpha=alpha,
            epsilon=epsilon,
            gamma=gamma,
            num_runs=num_runs,
            num_episodes=num_episodes,
            max_episode_steps=max_episode_steps,
            evaluation_episodes=evaluation_episodes,
            evaluation_max_steps=evaluation_max_steps,
            on_run_complete=progress.update,
        )
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    episode_arrays = {}
    for method in method_ids:
        for label, source in (
            ("lengths", lengths),
            ("truncated", truncations),
            ("last_states", last_states),
            ("evaluation_returns", evaluation),
            ("evaluation_truncated", eval_truncated),
        ):
            episode_arrays[f"{method}_{label}"] = source[method]
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **episode_arrays)
    write_json(output / "seeds.json", seeds)
    save_report(
        output,
        returns,
        steps=np.arange(1, num_episodes + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Undiscounted observed reward (prefix at cutoff)",
        title=f"{title} training returns",
        name="training",
    )
    save_report(
        output,
        {name: values.cumsum(axis=1) for name, values in lengths.items()},
        steps=np.arange(1, num_episodes + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title=f"{title} training interactions",
        name="interactions",
    )
    report = save_report(
        output,
        {name: values.mean(axis=1)[:, None] for name, values in evaluation.items()},
        steps=np.array([num_episodes]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title=f"{title} frozen greedy evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "training_truncations": {
                name: int(values.sum()) for name, values in truncations.items()
            },
            "evaluation_truncations": {
                name: int(values.sum()) for name, values in eval_truncated.items()
            },
            "bootstrap_mask": "Zero at true termination. At a cutoff, bootstrap from the observed successor before resetting.",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output
