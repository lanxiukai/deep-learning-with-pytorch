"""Reports and plots for goal-conditioned control experiments."""

import time

import numpy as np

from dl_utils.training.experiment_reporting import save_report, write_json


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
