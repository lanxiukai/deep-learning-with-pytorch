"""Fixed-policy MC prediction, plus optional reverse weighted MC control.

Current reading at a9023af: 7.2d-mc-td.md sections 5.1–5.2 keep basic
ordinary/weighted fixed-policy prediction. Reverse MC control is a retained
extension, with its historical formula reference at 16ff2bc, section 5.3.
Both existing experiments remain available with their distinct targets.

Input: complete random-walk episodes from a fixed covering uniform behavior.
Output: prediction errors, importance coverage, frozen control evaluation and
recorded behavior probabilities, trajectories, final tables and exact seeds.
Prerequisites: locked CPU environment; no dataset. No importance clipping.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.returns import (
    discounted_returns,
    suffix_importance_weights,
    visit_indices,
)
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/off_policy_mc"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 5
TARGET_RIGHT_PROBABILITY = 0.7
GAMMA = 0.95
SEED = 42
ALGORITHM_ID = 3020
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 200
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    for name, value in (
        ("NUM_RUNS", NUM_RUNS),
        ("NUM_EPISODES", NUM_EPISODES),
        ("EVALUATION_EPISODES", EVALUATION_EPISODES),
        ("EVALUATION_MAX_STEPS", EVALUATION_MAX_STEPS),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(GAMMA) or not 0 <= GAMMA <= 1:
        raise ValueError("GAMMA must lie in [0, 1].")
    if (
        not np.isfinite(TARGET_RIGHT_PROBABILITY)
        or not 0 <= TARGET_RIGHT_PROBABILITY <= 1
    ):
        raise ValueError("TARGET_RIGHT_PROBABILITY must lie in [0, 1].")
    mdp = random_walk(NUM_NONTERMINAL)
    behavior = np.full((mdp.num_states, 2), 0.5)
    target_policy = np.tile(
        [1 - TARGET_RIGHT_PROBABILITY, TARGET_RIGHT_PROBABILITY], (mdp.num_states, 1)
    )
    truth = exact_policy_value(mdp, target_policy, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "prediction_behavior": behavior,
            "prediction_target": target_policy,
            "prediction_visit_rule": "First visit in forward time; V ratio includes current action",
            "control_target": "Deterministic greedy, lowest-index exact tie; Q weight begins at following action",
            "training_episode_limit": None,
            "importance_ratio_clipping": False,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2d-mc-td.md sections 5.1–5.2: ordinary/weighted prediction",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2d-mc-td.md section 5.3: reverse MC control",
            "historical_theory_reference_role": "Historical formula reference for the retained control extension; not a curriculum task",
            "seed_recipe": {
                "entropy": SEED,
                "training_id": ALGORITHM_ID,
                "evaluation_id": ALGORITHM_ID + 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/returns.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    errors = {
        name: np.empty((NUM_RUNS, NUM_EPISODES))
        for name in ("ordinary_is", "weighted_is")
    }
    coverage = np.empty((NUM_RUNS, NUM_EPISODES))
    lengths = np.empty_like(coverage, dtype=int)
    maximum_weights = np.empty_like(coverage)
    evaluation = np.empty((NUM_RUNS, EVALUATION_EPISODES))
    eval_truncated = np.zeros_like(evaluation, dtype=bool)
    tables, seeds = {}, []
    logs = {
        key: []
        for key in (
            "states",
            "actions",
            "rewards",
            "behavior_probabilities",
            "target_probabilities",
        )
    }
    offsets = [0]
    for run in range(NUM_RUNS):
        action_rng, reward_rng, streams = make_rngs(SEED, run, ALGORITHM_ID)
        seeds.append({"run_index": run, "phase": "behavior", "streams": streams})
        ordinary, weighted = np.zeros(mdp.num_states), np.zeros(mdp.num_states)
        counts = np.zeros(mdp.num_states, dtype=int)
        weight_sums = np.zeros(mdp.num_states)
        q = np.zeros((mdp.num_states, mdp.num_actions))
        control_weights = np.zeros_like(q)
        for episode in range(NUM_EPISODES):
            state, terminated = mdp.start_state, False
            states, actions, rewards, behavior_probs, target_probs = [], [], [], [], []
            while not terminated:
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                states.append(state)
                actions.append(action)
                # Save probabilities actually used when collecting this action.
                behavior_probs.append(float(behavior[state, action]))
                target_probs.append(float(target_policy[state, action]))
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            targets = discounted_returns(rewards, GAMMA)
            weights = suffix_importance_weights(target_probs, behavior_probs)
            for time in visit_indices(states, first_visit=True):
                visited, weight = states[time], weights[time]
                counts[visited] += 1  # Zero-weight episodes still enter ordinary IS.
                ordinary[visited] += (
                    weight * targets[time] - ordinary[visited]
                ) / counts[visited]
                weight_sums[visited] += weight
                if weight_sums[visited] > 0:
                    weighted[visited] += (
                        weight
                        / weight_sums[visited]
                        * (targets[time] - weighted[visited])
                    )
            # Weighted Q control: current action is already conditioned upon.
            # Incorporate its ratio only after updating this pair and improving.
            total_return, weight = 0.0, 1.0
            for time in range(len(rewards) - 1, -1, -1):
                total_return = rewards[time] + GAMMA * total_return
                pair = states[time], actions[time]
                control_weights[pair] += weight
                q[pair] += weight / control_weights[pair] * (total_return - q[pair])
                greedy_action = int(np.argmax(q[states[time]]))
                if actions[time] != greedy_action:
                    break
                weight /= behavior_probs[time]
            for name, values in (("ordinary_is", ordinary), ("weighted_is", weighted)):
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            coverage[run, episode] = np.mean(weight_sums[~mdp.terminal] > 0)
            lengths[run, episode] = len(rewards)
            maximum_weights[run, episode] = weights.max()
            for key, items in zip(
                logs, (states, actions, rewards, behavior_probs, target_probs)
            ):
                logs[key].extend(items)
            offsets.append(offsets[-1] + len(rewards))
        for name, values in (
            ("ordinary", ordinary),
            ("weighted", weighted),
            ("counts", counts),
            ("weight_sums", weight_sums),
            ("control_q", q),
            ("control_weight_sums", control_weights),
        ):
            tables.setdefault(name, []).append(values.copy())
        frozen = np.eye(mdp.num_actions)[q.argmax(axis=1)]
        tables.setdefault("frozen_control_policy", []).append(frozen)
        tables.setdefault("exact_control_start_value", []).append(
            exact_policy_value(mdp, frozen, GAMMA)[mdp.start_state]
        )
        eval_actions, eval_rewards, streams = make_rngs(SEED, run, ALGORITHM_ID + 10000)
        seeds.append(
            {"run_index": run, "phase": "frozen_evaluation", "streams": streams}
        )
        for episode in range(EVALUATION_EPISODES):
            state, score, terminated = mdp.start_state, 0.0, False
            for time in range(EVALUATION_MAX_STEPS):
                action = int(eval_actions.choice(mdp.num_actions, p=frozen[state]))
                state, reward, terminated = mdp.sample(state, action, eval_rewards)
                score += GAMMA**time * reward
                if terminated:
                    break
            evaluation[run, episode] = score
            eval_truncated[run, episode] = not terminated
    np.savez_compressed(
        output / "final_tables.npz", allow_pickle=False, target_truth=truth, **tables
    )
    np.savez_compressed(
        output / "behavior_log.npz",
        allow_pickle=False,
        **{key: np.asarray(value) for key, value in logs.items()},
        offsets=np.asarray(offsets),
        run_index=np.repeat(np.arange(NUM_RUNS), NUM_EPISODES),
        episode_index=np.tile(np.arange(NUM_EPISODES), NUM_RUNS),
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        maximum_importance_weights=maximum_weights,
        positive_weight_coverage=coverage,
        evaluation_returns=evaluation,
        evaluation_truncated=eval_truncated,
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete behavior episodes",
        ylabel="Target-policy value RMSE",
        title="Ordinary and weighted off-policy MC prediction",
        metadata={
            "zero_weight_estimates": "Initialized zero until positive weight; coverage saved separately",
            "comparison": "Same complete logged episodes; no clipping",
        },
    )
    save_report(
        output,
        {"weighted_mc_control": evaluation.mean(axis=1)[:, None]},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen greedy discounted return",
        title="Weighted off-policy MC control: fresh-RNG evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2d-mc-td.md sections 5.1–5.2: ordinary/weighted prediction",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2d-mc-td.md section 5.3: reverse MC control",
            "historical_theory_reference_role": "Historical formula reference for the retained control extension; not a curriculum task",
            "training_truncations": 0,
            "evaluation_truncations": int(eval_truncated.sum()),
            "all_runs_retained": True,
            "environment_steps_per_run": lengths.sum(axis=1),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
