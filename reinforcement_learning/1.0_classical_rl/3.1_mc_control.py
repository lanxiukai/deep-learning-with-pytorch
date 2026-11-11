"""Learn epsilon-soft MC control, then evaluate a frozen greedy policy.

Input: proper random walk; one behavior-policy snapshot per complete episode.
Output: training returns, fresh-RNG frozen evaluation, final Q/counts and seeds.
Prerequisites: locked CPU NumPy/Matplotlib environment; no external data.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.reporting import create_run, save_report, write_json
from dl_utils.classical_rl.returns import discounted_returns, visit_indices
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/mc_control"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 7
GAMMA = 0.95
EPSILON = 0.2
SEED = 42
ALGORITHM_ID = 3010
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 300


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
    if not np.isfinite(EPSILON) or not 0 < EPSILON <= 1:
        raise ValueError(
            "EPSILON must lie in (0, 1] for almost-sure complete episodes."
        )
    mdp = random_walk(NUM_NONTERMINAL)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "first_visit_state_action": True,
            "training_episode_limit": None,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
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
            *[
                Path(f"dl_utils/classical_rl/{name}.py")
                for name in (
                    "tabular",
                    "policies",
                    "returns",
                    "randomness",
                    "reporting",
                )
            ],
        ],
        project_root=PROJECT_ROOT,
    )
    training_returns = np.empty((NUM_RUNS, NUM_EPISODES))
    lengths = np.empty_like(training_returns, dtype=int)
    evaluation = np.empty((NUM_RUNS, EVALUATION_EPISODES))
    evaluation_truncated = np.zeros_like(evaluation, dtype=bool)
    evaluation_lengths = np.empty_like(evaluation, dtype=int)
    final_q, final_counts, final_policies, exact_scores, seeds = [], [], [], [], []
    for run in range(NUM_RUNS):
        action_rng, reward_rng, streams = make_rngs(SEED, run, ALGORITHM_ID)
        seeds.append({"run_index": run, "phase": "training", "streams": streams})
        q = np.zeros((mdp.num_states, mdp.num_actions))
        counts = np.zeros_like(q, dtype=int)
        policy = epsilon_greedy_probabilities(q, EPSILON)
        for episode in range(NUM_EPISODES):
            # Freeze this epsilon-soft behavior until the episode truly ends.
            episode_policy = policy.copy()
            state, terminated = mdp.start_state, False
            pairs, rewards = [], []
            while not terminated:
                action = int(
                    action_rng.choice(mdp.num_actions, p=episode_policy[state])
                )
                pairs.append((state, action))
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            targets = discounted_returns(rewards, GAMMA)
            for time in visit_indices(pairs, first_visit=True):
                pair = pairs[time]
                counts[pair] += 1
                q[pair] += (targets[time] - q[pair]) / counts[pair]
            # Improve only after completing all return updates.
            policy = epsilon_greedy_probabilities(q, EPSILON)
            training_returns[run, episode] = targets[0]
            lengths[run, episode] = len(rewards)
        frozen_policy = epsilon_greedy_probabilities(q, 0.0)
        exact_scores.append(
            exact_policy_value(mdp, frozen_policy, GAMMA)[mdp.start_state]
        )
        final_q.append(q.copy())
        final_counts.append(counts.copy())
        final_policies.append(frozen_policy.copy())
        eval_actions, eval_rewards, streams = make_rngs(SEED, run, ALGORITHM_ID + 10000)
        seeds.append(
            {"run_index": run, "phase": "frozen_evaluation", "streams": streams}
        )
        for episode in range(EVALUATION_EPISODES):
            state, score, terminated = mdp.start_state, 0.0, False
            episode_length = 0
            for time in range(EVALUATION_MAX_STEPS):
                episode_length += 1
                action = int(
                    eval_actions.choice(mdp.num_actions, p=frozen_policy[state])
                )
                state, reward, terminated = mdp.sample(state, action, eval_rewards)
                score += GAMMA**time * reward
                if terminated:
                    break
            evaluation[run, episode] = score
            evaluation_lengths[run, episode] = episode_length
            evaluation_truncated[run, episode] = not terminated
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        q=final_q,
        counts=final_counts,
        greedy_policies=final_policies,
        exact_greedy_start_values=exact_scores,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        training_lengths=lengths,
        evaluation_returns=evaluation,
        evaluation_lengths=evaluation_lengths,
        evaluation_truncated=evaluation_truncated,
    )
    write_json(output / "seeds.json", seeds)
    save_report(
        output,
        {"epsilon_soft_mc": training_returns},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Discounted observed return",
        title="Epsilon-soft first-visit MC control",
        name="training",
    )
    report = save_report(
        output,
        {
            "sampled_greedy": evaluation.mean(axis=1)[:, None],
            "exact_greedy": np.asarray(exact_scores)[:, None],
        },
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen greedy start value",
        title="MC control: frozen evaluation with fresh random streams",
        name="evaluation",
        metadata={
            "evaluation_unit": "Mean of fresh episodes per independent training run",
            "cutoff_returns_are_observed_prefixes": True,
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "training_truncations": 0,
            "evaluation_truncations": int(evaluation_truncated.sum()),
            "environment_steps_per_run": lengths.sum(axis=1),
            "all_runs_retained": True,
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
