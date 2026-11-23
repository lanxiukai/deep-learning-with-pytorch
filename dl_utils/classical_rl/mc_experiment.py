"""Run and evaluate the two tabular MC control experiments."""

from pathlib import Path

import numpy as np
from tqdm import trange

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.monte_carlo import sample_episode
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json


def run_mc_experiment(
    mdp,
    train,
    *,
    entry,
    output_dir,
    config,
    training_label,
    num_runs,
    num_episodes,
    gamma,
    seed,
    algorithm_id,
    evaluation_episodes,
    evaluation_max_steps,
    **training_options,
):
    output = create_run(
        output_dir,
        {
            **config,
            **training_options,
            "algorithm": train.__name__,
            "num_runs": num_runs,
            "num_episodes": num_episodes,
            "gamma": gamma,
            "training_episode_limit": None,
            "evaluation_episodes": evaluation_episodes,
            "evaluation_max_steps": evaluation_max_steps,
            "seed": seed,
            "training_id": algorithm_id,
            "evaluation_id": algorithm_id + 10000,
        },
        sources=[
            Path(entry),
            Path(__file__),
            Path("dl_utils/classical_rl/monte_carlo.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=infer_project_root(),
    )
    runs, greedy_policies, exact_scores, seeds = [], [], [], []
    evaluation = np.empty((num_runs, evaluation_episodes))
    eval_lengths = np.empty_like(evaluation, dtype=int)
    eval_truncated = np.empty_like(evaluation, dtype=bool)
    for index in trange(num_runs, desc=train.__name__, unit="run"):
        actions, transitions, streams = make_rngs(seed, index, algorithm_id)
        seeds.append({"run_index": index, "phase": "training", "streams": streams})
        run, greedy = train(
            mdp, num_episodes, gamma, actions, transitions, **training_options
        )
        runs.append(run)
        greedy_policies.append(greedy)
        exact_scores.append(exact_policy_value(mdp, greedy, gamma)[mdp.start_state])

        actions, transitions, streams = make_rngs(seed, index, algorithm_id + 10000)
        seeds.append(
            {"run_index": index, "phase": "frozen_evaluation", "streams": streams}
        )
        for episode in range(evaluation_episodes):
            _, rewards, terminated = sample_episode(
                mdp,
                greedy,
                mdp.start_state,
                actions,
                transitions,
                max_steps=evaluation_max_steps,
            )
            evaluation[index, episode] = sum(
                gamma**t * r for t, r in enumerate(rewards)
            )
            eval_lengths[index, episode] = len(rewards)
            eval_truncated[index, episode] = not terminated

    counts = np.array([run.counts for run in runs])
    starts = np.array([run.start_counts for run in runs])
    lengths = np.array([run.lengths for run in runs])
    np.savez_compressed(
        output / "final_tables.npz",
        q=[run.q for run in runs],
        counts=counts,
        start_counts=starts,
        policies=[run.policy for run in runs],
        greedy_policies=greedy_policies,
        exact_greedy_start_values=exact_scores,
    )
    np.savez_compressed(
        output / "episodes.npz",
        training_lengths=lengths,
        evaluation_returns=evaluation,
        evaluation_lengths=eval_lengths,
        evaluation_truncated=eval_truncated,
    )
    write_json(output / "seeds.json", seeds)
    write_json(
        output / "protocol.json",
        {
            "start_pair_coverage_per_run": (starts[:, ~mdp.terminal] > 0).mean(
                axis=(1, 2)
            ),
            "state_action_coverage_per_run": (counts[:, ~mdp.terminal] > 0).mean(
                axis=(1, 2)
            ),
            "state_action_updates_per_run": counts.sum(axis=(1, 2)),
            "environment_steps_per_run": lengths.sum(axis=1),
            "evaluation_truncations": int(eval_truncated.sum()),
        },
    )
    save_report(
        output,
        {training_label: np.array([run.returns for run in runs])},
        steps=np.arange(1, num_episodes + 1),
        xlabel="Complete training episodes",
        ylabel="Discounted observed return",
        title="MC control training returns",
        name="training",
    )
    save_report(
        output,
        {
            "sampled_greedy": evaluation.mean(axis=1)[:, None],
            "exact_greedy": np.array(exact_scores)[:, None],
        },
        steps=np.array([num_episodes]),
        xlabel="Training episodes",
        ylabel="Frozen greedy start value",
        title="Greedy policy evaluation from the environment start",
        name="evaluation",
        metadata={"cutoff_returns_are_observed_prefixes": True},
    )
    print(output)
    return output
