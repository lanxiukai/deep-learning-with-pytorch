"""Compare four online learners on one fixed stationary Bernoulli bandit.

Input: the probabilities, independent-run budget, and hyperparameters below.
Output: raw trajectories, learner states, metric tables, and a summary PNG in
a unique directory under OUTPUT_DIR. No dataset or GPU is required; use the
repository's existing locked environment, including NumPy and Matplotlib.

Run from the repository root:
    uv run --locked --no-sync python reinforcement_learning/1.0_tabular_foundations/1.0_bandit_comparison.py

Importing this entry does not run an experiment or change a global RNG.
"""

import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from dl_utils.classical_rl.artifacts import (
    save_summary_plot,
    save_tables,
    snapshot_sources,
    write_json,
)
from dl_utils.classical_rl.bandits import (
    UCB1,
    BernoulliBandit,
    EpsilonGreedy,
    GradientBandit,
    Learner,
    ThompsonSampling,
    positive_integer,
    positive_number,
)
from dl_utils.classical_rl.evaluation import curve_statistics, trajectory_metrics
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/multi_armed_bandit"
PROBABILITIES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80)
NUM_RUNS = 100
NUM_STEPS = 5000
SEED = 42
EPSILON = 0.10
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0
GRADIENT_STEP_SIZE = 0.10

# These IDs are part of the seed recipe; changing display order does not change them.
ALGORITHM_IDS = {
    "epsilon_greedy": 0,
    "ucb1": 1,
    "thompson_sampling": 2,
    "gradient_bandit": 3,
}
LABELS = {
    "epsilon_greedy": "Epsilon-greedy",
    "ucb1": "UCB1",
    "thompson_sampling": "Thompson sampling",
    "gradient_bandit": "Gradient bandit",
}
METRICS = {
    "cumulative_reward": "Cumulative realized reward",
    "cumulative_optimal_action_proportion": "Cumulative optimal-action proportion",
    "cumulative_pseudo_regret": "Cumulative pseudo-regret",
}
STATISTICS = ("mean", "std", "q10", "q90")


@dataclass(frozen=True)
class ExperimentConfig:
    probabilities: tuple[float, ...]
    num_runs: int
    num_steps: int
    seed: int
    epsilon: float
    prior_alpha: float
    prior_beta: float
    gradient_step_size: float

    def __post_init__(self):
        task = BernoulliBandit(self.probabilities)
        object.__setattr__(self, "probabilities", tuple(map(float, task.probabilities)))
        positive_integer(self.num_runs, "num_runs")
        if self.num_runs < 2:
            raise ValueError("num_runs must be at least 2 for across-run dispersion.")
        positive_integer(self.num_steps, "num_steps")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer.")
        if not np.isfinite(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1].")
        positive_number(self.prior_alpha, "prior_alpha")
        positive_number(self.prior_beta, "prior_beta")
        positive_number(self.gradient_step_size, "gradient_step_size")


def make_learner(name: str, config: ExperimentConfig) -> Learner:
    num_arms = len(config.probabilities)
    match name:
        case "epsilon_greedy":
            return EpsilonGreedy(num_arms, config.epsilon)
        case "ucb1":
            return UCB1(num_arms)
        case "thompson_sampling":
            return ThompsonSampling(num_arms, config.prior_alpha, config.prior_beta)
        case "gradient_bandit":
            return GradientBandit(num_arms, config.gradient_step_size)
        case _:
            raise ValueError(f"Unknown algorithm: {name}")


def main():
    config = ExperimentConfig(
        probabilities=PROBABILITIES,
        num_runs=NUM_RUNS,
        num_steps=NUM_STEPS,
        seed=SEED,
        epsilon=EPSILON,
        prior_alpha=PRIOR_ALPHA,
        prior_beta=PRIOR_BETA,
        gradient_step_size=GRADIENT_STEP_SIZE,
    )
    started = datetime.now(UTC)
    start_time = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(
        tempfile.mkdtemp(prefix=f"run-{started:%Y%m%dT%H%M%S.%fZ}-", dir=OUTPUT_DIR)
    )
    write_json(output_dir / "config.json", asdict(config))
    source_snapshots = snapshot_sources(
        PROJECT_ROOT,
        output_dir,
        [
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/bandits.py"),
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/classical_rl/evaluation.py"),
            Path("dl_utils/classical_rl/artifacts.py"),
        ],
    )

    task = BernoulliBandit(config.probabilities)  # Reused unchanged by every run.
    trajectories = {}
    curves = {}
    final_rows = []
    final_states = []
    seeds = []
    print(f"Fixed task: {list(config.probabilities)}", flush=True)
    print(f"{config.num_runs} independent runs × {config.num_steps} pulls per method.")
    print(f"Artifacts: {output_dir}", flush=True)
    for algorithm, algorithm_id in ALGORITHM_IDS.items():
        actions = np.empty((config.num_runs, config.num_steps), dtype=np.int64)
        rewards = np.empty_like(actions)
        for run_index in range(config.num_runs):
            action_rng, reward_rng, streams = make_rngs(
                config.seed, run_index, algorithm_id
            )
            learner = make_learner(algorithm, config)
            for time_step in range(config.num_steps):
                action = learner.select_action(action_rng)
                reward = task.sample(action, reward_rng)
                learner.update(action, reward)
                actions[run_index, time_step] = action
                rewards[run_index, time_step] = reward
            seeds.append(
                {"algorithm": algorithm, "run_index": run_index, "streams": streams}
            )
            final_states.append(
                {
                    "algorithm": algorithm,
                    "run_index": run_index,
                    "state": learner.state(),
                }
            )

        # Evaluate the full learning trajectories only after this method's runs.
        trajectories[f"{algorithm}_actions"] = actions
        trajectories[f"{algorithm}_rewards"] = rewards
        metrics = trajectory_metrics(actions, rewards, config.probabilities)
        curves[algorithm] = {
            metric: curve_statistics(values) for metric, values in metrics.items()
        }
        for run_index in range(config.num_runs):
            final_rows.append(
                {
                    "algorithm": algorithm,
                    "run_index": run_index,
                    **{
                        metric: float(values[run_index, -1])
                        for metric, values in metrics.items()
                    },
                }
            )
        statistics = curves[algorithm]["cumulative_pseudo_regret"]
        print(
            f"{LABELS[algorithm]} complete: final pseudo-regret mean "
            f"{statistics['mean'][-1]:.2f}, SD {statistics['std'][-1]:.2f}.",
            flush=True,
        )

    # Save raw observations and terminal states before their derived summaries.
    np.savez_compressed(output_dir / "trajectories.npz", **trajectories)
    write_json(output_dir / "seeds.json", seeds)
    write_json(output_dir / "final_states.json", final_states)
    save_tables(
        output_dir,
        curves,
        final_rows,
        metric_names=tuple(METRICS),
        statistic_names=STATISTICS,
    )
    save_summary_plot(
        output_dir / "summary.png",
        curves,
        steps=np.arange(1, config.num_steps + 1),
        metric_labels=METRICS,
        algorithm_labels=LABELS,
        title=(
            "Stationary Bernoulli bandit | "
            f"{config.num_runs} independent runs per algorithm | "
            f"{config.num_steps} pulls per run\n"
            f"Arm success probabilities: {list(config.probabilities)}"
        ),
        caption=(
            "Lines: across-run means. Shading: empirical 10th–90th percentiles across full "
            "learning runs, not confidence intervals.\n"
            "Fixed task and hyperparameters. These are learning-policy metrics, "
            "not frozen-policy evaluation or general algorithm rankings."
        ),
        metric_limits={"cumulative_optimal_action_proportion": (0, 1)},
    )
    protocol = {
        "schema_version": 1,
        "status": "complete",
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": time.perf_counter() - start_time,
        "runtime": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "numpy": np.__version__,
            "matplotlib": version("matplotlib"),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "task": "One fixed stationary Bernoulli bandit; independent rewards per pull.",
        "evaluation_object": "The full online learning process, with updates after every pull.",
        "frozen_policy_evaluation": False,
        "hyperparameter_search": False,
        "algorithm_ids": ALGORITHM_IDS,
        "seed_recipe": {
            "bit_generator": "PCG64",
            "entropy": config.seed,
            "spawn_key": ["run_index", "algorithm_id", "stream_id"],
            "stream_ids": {"actions": 0, "rewards": 1},
            "pool_size": 4,
            "note": "All run/algorithm/purpose streams are distinct; no global RNG is seeded.",
        },
        "algorithm_rules": {
            "epsilon_greedy": "Zero initial values; sample-average updates; fixed epsilon.",
            "ucb1": "Visit arms 0..K-1 once, then Q + sqrt(2*log(t+1)/N); t is prior pulls.",
            "thompson_sampling": "Independent Beta priors; selected arm adds reward to alpha and 1-reward to beta.",
            "gradient_bandit": "Zero preferences; stable softmax; old policy and prior-reward mean baseline; update baseline last, initial 0.",
            "score_ties": "Uniform among exactly tied maxima; UCB initialization uses index order.",
        },
        "metric_definitions": {
            "cumulative_reward": "sum(rewards[:t]); realized reward during learning.",
            "cumulative_optimal_action_proportion": "sum(p[action] == max(p) for first t actions) / t; all exact optimal ties count.",
            "cumulative_pseudo_regret": "sum(max(p) - p[action] for first t actions); not oracle reward minus realized reward.",
        },
        "uncertainty": {
            "unit": "An independent full learning run on this one fixed task.",
            "mean": "Equal weight for each full run at each pull.",
            "std": "Sample standard deviation across runs, ddof=1.",
            "q10_q90": "Pointwise empirical quantiles using NumPy's default linear interpolation; descriptive dispersion, not confidence intervals.",
            "limitations": "No uncertainty over sampled tasks, no frozen-policy evaluation, and no general algorithm ranking.",
        },
        "source_snapshot": source_snapshots,
    }
    write_json(output_dir / "protocol.json", protocol)
    print(f"Saved summary.png and reconstructible records in {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
