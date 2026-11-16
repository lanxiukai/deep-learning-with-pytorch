"""Compare online learning and frozen policies on one Bernoulli bandit.

Input: the probabilities, independent-run budget, and hyperparameters below.
Output: learning trajectories, learner states, metric tables, and a summary PNG
in a unique directory under OUTPUT_DIR. Separate frozen_policy/ records evaluate
the terminal policy without updates or training RNG draws. Value learners deploy
greedily (TS uses posterior means); gradient variants retain stochastic softmax.
No dataset or GPU is required; use the repository's locked environment.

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
EVALUATION_STEPS = 1000
SEED = 42
EPSILON = 0.10
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0
GRADIENT_STEP_SIZE = 0.10
GRADIENT_BASELINE_STEP_SIZE = 0.10
GRADIENT_INITIAL_BASELINE = 0.0
EVALUATION_ID_OFFSET = 10000

# These IDs are part of the seed recipe; changing display order does not change them.
ALGORITHM_IDS = {
    "epsilon_greedy": 0,
    "ucb1": 1,
    "thompson_sampling": 2,
    "gradient_bandit": 3,
    "gradient_bandit_ema": 4,
    "gradient_bandit_no_baseline": 5,
}
LABELS = {
    "epsilon_greedy": "Epsilon-greedy",
    "ucb1": "UCB1",
    "thompson_sampling": "Thompson sampling",
    "gradient_bandit": "Gradient: history average",
    "gradient_bandit_ema": "Gradient: EMA",
    "gradient_bandit_no_baseline": "Gradient: no baseline",
}
METRICS = {
    "cumulative_reward": "Cumulative realized reward",
    "cumulative_optimal_action_proportion": "Cumulative optimal-action proportion",
    "cumulative_pseudo_regret": "Cumulative pseudo-regret",
}
STATISTICS = ("mean", "std", "q10", "q90")
FROZEN_METRICS = {
    "reward_per_pull": "Realized reward per pull",
    "optimal_action_proportion": "Optimal-action proportion",
    "pseudo_regret_per_pull": "Pseudo-regret per pull",
}
EXACT_FROZEN_METRICS = (
    "expected_reward_per_pull",
    "optimal_action_probability",
    "expected_pseudo_regret_per_pull",
)
DEPLOYMENT_RULES = {
    "epsilon_greedy": "Greedy final Q, epsilon=0; uniform exact maximum ties.",
    "ucb1": "Greedy final Q, no UCB bonus; uniform exact maximum ties.",
    "thompson_sampling": "Greedy posterior means alpha/(alpha+beta); uniform exact maximum ties, no posterior draws.",
    "gradient_bandit": "Sample the final softmax preferences; freeze preferences and baseline.",
    "gradient_bandit_ema": "Sample the final softmax preferences; freeze preferences and baseline.",
    "gradient_bandit_no_baseline": "Sample the final softmax preferences; freeze preferences and zero baseline.",
}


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
    evaluation_steps: int = 1000
    gradient_baseline_step_size: float = 0.1
    gradient_initial_baseline: float = 0.0

    def __post_init__(self):
        task = BernoulliBandit(self.probabilities)
        object.__setattr__(self, "probabilities", tuple(map(float, task.probabilities)))
        positive_integer(self.num_runs, "num_runs")
        if self.num_runs < 2:
            raise ValueError("num_runs must be at least 2 for across-run dispersion.")
        positive_integer(self.num_steps, "num_steps")
        positive_integer(self.evaluation_steps, "evaluation_steps")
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
        if (
            not np.isfinite(self.gradient_baseline_step_size)
            or not 0 < self.gradient_baseline_step_size <= 1
        ):
            raise ValueError("gradient_baseline_step_size must lie in (0, 1].")
        if not np.isfinite(self.gradient_initial_baseline):
            raise ValueError("gradient_initial_baseline must be finite.")


def make_learner(name: str, config: ExperimentConfig) -> Learner:
    num_arms = len(config.probabilities)
    match name:
        case "epsilon_greedy":
            return EpsilonGreedy(num_arms, config.epsilon)
        case "ucb1":
            return UCB1(num_arms)
        case "thompson_sampling":
            return ThompsonSampling(num_arms, config.prior_alpha, config.prior_beta)
        case "gradient_bandit" | "gradient_bandit_ema" | "gradient_bandit_no_baseline":
            baseline_mode = {
                "gradient_bandit": "history_average",
                "gradient_bandit_ema": "ema",
                "gradient_bandit_no_baseline": "none",
            }[name]
            return GradientBandit(
                num_arms,
                config.gradient_step_size,
                baseline_mode=baseline_mode,
                baseline_step_size=config.gradient_baseline_step_size,
                initial_baseline=config.gradient_initial_baseline,
            )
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
        evaluation_steps=EVALUATION_STEPS,
        gradient_baseline_step_size=GRADIENT_BASELINE_STEP_SIZE,
        gradient_initial_baseline=GRADIENT_INITIAL_BASELINE,
    )
    started = datetime.now(UTC)
    start_time = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(
        tempfile.mkdtemp(prefix=f"run-{started:%Y%m%dT%H%M%S.%fZ}-", dir=OUTPUT_DIR)
    )
    frozen_dir = output_dir / "frozen_policy"
    frozen_dir.mkdir()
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
    frozen_trajectories = {}
    frozen_curves = {}
    frozen_final_rows = []
    frozen_policies = []
    frozen_seeds = []
    costs = {}
    print(f"Fixed task: {list(config.probabilities)}", flush=True)
    print(f"{config.num_runs} independent runs × {config.num_steps} pulls per method.")
    print(f"Frozen terminal policies: {config.evaluation_steps} fresh pulls per run.")
    print(f"Artifacts: {output_dir}", flush=True)
    for algorithm, algorithm_id in ALGORITHM_IDS.items():
        actions = np.empty((config.num_runs, config.num_steps), dtype=np.int64)
        rewards = np.empty_like(actions)
        evaluation_actions = np.empty(
            (config.num_runs, config.evaluation_steps), dtype=np.int64
        )
        evaluation_rewards = np.empty_like(evaluation_actions)
        policy_probabilities = np.empty((config.num_runs, task.num_arms))
        training_seconds, evaluation_seconds = 0.0, 0.0
        for run_index in range(config.num_runs):
            action_rng, reward_rng, streams = make_rngs(
                config.seed, run_index, algorithm_id
            )
            learner = make_learner(algorithm, config)
            phase_start = time.perf_counter()
            for time_step in range(config.num_steps):
                action = learner.select_action(action_rng)
                reward = task.sample(action, reward_rng)
                learner.update(action, reward)
                actions[run_index, time_step] = action
                rewards[run_index, time_step] = reward
            training_seconds += time.perf_counter() - phase_start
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
            # Construct deployment probabilities only from learned state, never true means.
            phase_start = time.perf_counter()
            frozen_policy = learner.frozen_action_probabilities()
            frozen_policy.setflags(write=False)
            policy_probabilities[run_index] = frozen_policy
            frozen_policies.append(
                {
                    "algorithm": algorithm,
                    "run_index": run_index,
                    "action_probabilities": frozen_policy.tolist(),
                }
            )
            # The existing +10000 namespace leaves every training stream untouched.
            eval_action_rng, eval_reward_rng, eval_streams = make_rngs(
                config.seed, run_index, algorithm_id + EVALUATION_ID_OFFSET
            )
            frozen_seeds.append(
                {
                    "algorithm": algorithm,
                    "run_index": run_index,
                    "streams": eval_streams,
                }
            )
            for time_step in range(config.evaluation_steps):
                action = int(eval_action_rng.choice(task.num_arms, p=frozen_policy))
                reward = task.sample(action, eval_reward_rng)
                evaluation_actions[run_index, time_step] = action
                evaluation_rewards[run_index, time_step] = reward
            evaluation_seconds += time.perf_counter() - phase_start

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
        frozen_trajectories[f"{algorithm}_actions"] = evaluation_actions
        frozen_trajectories[f"{algorithm}_rewards"] = evaluation_rewards
        evaluation_metrics = trajectory_metrics(
            evaluation_actions, evaluation_rewards, config.probabilities
        )
        pulls = np.arange(1, config.evaluation_steps + 1)
        frozen_metrics = {
            "reward_per_pull": evaluation_metrics["cumulative_reward"] / pulls,
            "optimal_action_proportion": evaluation_metrics[
                "cumulative_optimal_action_proportion"
            ],
            "pseudo_regret_per_pull": evaluation_metrics["cumulative_pseudo_regret"]
            / pulls,
        }
        # Only the evaluator uses true means for exact frozen-policy scores.
        means = task.probabilities
        exact_metrics = {
            "expected_reward_per_pull": policy_probabilities @ means,
            "optimal_action_probability": policy_probabilities[
                :, means == means.max()
            ].sum(axis=1),
            "expected_pseudo_regret_per_pull": policy_probabilities
            @ (means.max() - means),
        }
        frozen_metrics.update(
            {
                metric: np.broadcast_to(values[:, None], evaluation_actions.shape)
                for metric, values in exact_metrics.items()
            }
        )
        frozen_curves[algorithm] = {
            metric: curve_statistics(values)
            for metric, values in frozen_metrics.items()
        }
        for run_index in range(config.num_runs):
            frozen_final_rows.append(
                {
                    "algorithm": algorithm,
                    "run_index": run_index,
                    **{
                        metric: float(values[run_index, -1])
                        for metric, values in frozen_metrics.items()
                    },
                }
            )
        costs[algorithm] = {
            "training_pulls": config.num_runs * config.num_steps,
            "learner_updates": config.num_runs * config.num_steps,
            "frozen_evaluation_pulls": config.num_runs * config.evaluation_steps,
            "training_loop_seconds": training_seconds,
            "frozen_evaluation_loop_seconds": evaluation_seconds,
        }
        statistics = curves[algorithm]["cumulative_pseudo_regret"]
        print(
            f"{LABELS[algorithm]} complete: final pseudo-regret mean "
            f"{statistics['mean'][-1]:.2f}, SD {statistics['std'][-1]:.2f}; "
            f"frozen reward/pull {frozen_metrics['reward_per_pull'][:, -1].mean():.4f}.",
            flush=True,
        )

    # Save raw observations and terminal states before their derived summaries.
    np.savez_compressed(output_dir / "trajectories.npz", **trajectories)
    write_json(output_dir / "seeds.json", seeds)
    write_json(output_dir / "final_states.json", final_states)
    np.savez_compressed(frozen_dir / "trajectories.npz", **frozen_trajectories)
    write_json(frozen_dir / "seeds.json", frozen_seeds)
    write_json(frozen_dir / "policies.json", frozen_policies)
    save_tables(
        output_dir,
        curves,
        final_rows,
        metric_names=tuple(METRICS),
        statistic_names=STATISTICS,
    )
    save_tables(
        frozen_dir,
        frozen_curves,
        frozen_final_rows,
        metric_names=(*FROZEN_METRICS, *EXACT_FROZEN_METRICS),
        statistic_names=STATISTICS,
    )
    save_summary_plot(
        output_dir / "summary.png",
        curves,
        steps=np.arange(1, config.num_steps + 1),
        metric_labels=METRICS,
        algorithm_labels=LABELS,
        title=(
            "Training: stationary Bernoulli bandit | "
            f"{config.num_runs} independent runs per algorithm | "
            f"{config.num_steps} pulls per run\n"
            f"Arm success probabilities: {list(config.probabilities)}"
        ),
        caption=(
            "Lines: across-run means. Shading: empirical 10th–90th percentiles across full "
            "learning runs, not confidence intervals.\n"
            "Fixed task and hyperparameters. These are learning-policy metrics, "
            "including exploration costs. Frozen-policy results are saved separately."
        ),
        metric_limits={"cumulative_optimal_action_proportion": (0, 1)},
    )
    save_summary_plot(
        frozen_dir / "summary.png",
        frozen_curves,
        steps=np.arange(1, config.evaluation_steps + 1),
        metric_labels=FROZEN_METRICS,
        algorithm_labels=LABELS,
        title=(
            "Frozen terminal policies: stationary Bernoulli bandit | "
            f"{config.num_runs} independently trained policies per algorithm\n"
            f"{config.evaluation_steps} independent evaluation pulls per policy; no updates"
        ),
        caption=(
            "Lines: equal-weight means across trained policies. Shading: 10th–90th "
            "percentiles of per-policy evaluation means, not confidence intervals.\n"
            "Q/posterior-mean greedy and stochastic softmax are distinct deployment "
            "rules on one fixed task; these results are not general algorithm rankings."
        ),
        metric_limits={
            "reward_per_pull": (0, 1),
            "optimal_action_proportion": (0, 1),
        },
        x_label="Evaluation pulls per frozen policy",
    )
    protocol = {
        "schema_version": 2,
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
        "evaluation_object": "The full online learning process and, separately, its frozen terminal deployment policies.",
        "frozen_policy_evaluation": True,
        "hyperparameter_search": False,
        "algorithm_ids": ALGORITHM_IDS,
        "seed_recipe": {
            "bit_generator": "PCG64",
            "entropy": config.seed,
            "spawn_key": ["run_index", "algorithm_id", "stream_id"],
            "stream_ids": {"actions": 0, "rewards": 1},
            "frozen_evaluation_algorithm_id_offset": EVALUATION_ID_OFFSET,
            "pool_size": 4,
            "note": "All run/algorithm/purpose streams are distinct; no global RNG is seeded.",
        },
        "algorithm_rules": {
            "epsilon_greedy": "Zero initial values; sample-average updates; fixed epsilon.",
            "ucb1": "Visit arms 0..K-1 once, then Q + sqrt(2*log(t+1)/N); t is prior pulls.",
            "thompson_sampling": "Independent Beta priors; selected arm adds reward to alpha and 1-reward to beta.",
            "gradient_bandit": "Zero preferences; stable softmax; old policy and prior-reward mean baseline; update baseline last, initial gradient_initial_baseline.",
            "gradient_bandit_ema": "Zero preferences; stable softmax; old policy and old EMA baseline; initial gradient_initial_baseline, update baseline last with gradient_baseline_step_size.",
            "gradient_bandit_no_baseline": "Stable softmax; baseline fixed at zero; same preference step size as the other gradient variants.",
            "score_ties": "Uniform among exactly tied maxima; UCB initialization uses index order.",
        },
        "frozen_evaluation": {
            "directory": "frozen_policy/",
            "selection": "Terminal state at the fixed training budget; no checkpoint, seed, or hyperparameter selection.",
            "pulls_per_trained_policy": config.evaluation_steps,
            "learner_updates": 0,
            "rng": "Separate make_rngs namespace: algorithm_id + 10000; training streams are not consumed.",
            "action_rules": DEPLOYMENT_RULES,
            "policy_construction_information": "Learned values, posterior parameters, or preferences only; no true arm means.",
            "metric_definitions": {
                "reward_per_pull": "Realized reward sum / evaluation pulls; one score per trained policy.",
                "optimal_action_proportion": "Proportion of evaluation actions with true mean equal to max(p).",
                "pseudo_regret_per_pull": "sum(max(p)-p[action]) / evaluation pulls.",
                "expected_reward_per_pull": "sum(frozen_action_probability * true_mean); evaluator only.",
                "optimal_action_probability": "Frozen probability mass on all truly optimal arms; evaluator only.",
                "expected_pseudo_regret_per_pull": "sum(frozen_action_probability * (max(p)-true_mean)); evaluator only.",
            },
            "curves": "Running per-policy sample means; exact expectations are constant across evaluation pulls.",
            "aggregation": "Score each trained policy first; equal weight across independent training runs, never treat all evaluation pulls as independent training runs.",
            "limitations": "Different declared deployment rules; one fixed task, no general algorithm ranking or unseen-task claim.",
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
            "frozen_unit": "One terminal trained policy with its evaluation-pull mean; exact expectation scores remove conditional evaluation noise.",
            "limitations": "No uncertainty over sampled tasks and no general algorithm ranking; SD/quantiles are descriptive, not confidence intervals.",
        },
        "costs": costs,
        "theory_reference": {
            "repository": "ai-notebooks (read-only reference, not a runtime dependency)",
            "commit": "9313f2c11cea1a9d69bf025ceb193a1bf84e2b8d",
            "directory": "notebooks/ai-learning/reading-guide/7-reinforcement-learning/",
            "sections": {
                "7.1a-rl-implementation-plan.md": "Sections 0–1: evidence boundaries and shared classical experiments.",
                "7.2b-bandits.md": "Sections 1.2, 5.2–5.3, 7: learning reward, old baselines, stopping and deployment.",
                "7.5-rl-data-and-evaluation.md": "Sections 1.1, 2–4, 6–7: frozen execution rules, per-run aggregation, selection, costs, and uncertainty.",
            },
        },
        "source_snapshot": source_snapshots,
    }
    write_json(output_dir / "protocol.json", protocol)
    print(f"Saved summary.png and reconstructible records in {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
