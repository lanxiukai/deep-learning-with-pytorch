"""TD(lambda) with accumulating/replacing traces and a frozen-value identity.

Input: fixed-policy random-walk samples, explicit gamma/lambda and budgets.
Output: prediction curves, final values/counts, episode end flags, seeds and
an offline accumulating forward/backward check on a repeated-state trajectory.
Prerequisites: locked CPU environment. No claim of general online equivalence.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.reporting import create_run, save_report, write_json
from dl_utils.classical_rl.returns import lambda_returns
from dl_utils.classical_rl.tabular import exact_policy_value, random_walk
from dl_utils.classical_rl.tabular_updates import advance_trace
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/td_lambda"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
NUM_NONTERMINAL = 5
ALPHA = 0.1
GAMMA = 1.0
TRACE_DECAY = 0.8
SEED = 42
METHOD_IDS = {"td_0": 5200, "accumulating": 5201, "replacing": 5202}


def frozen_consistency(
    states, rewards, frozen_values, gamma, trace_decay, *, terminated
):
    """Compare offline total increments without mutating the value snapshot.

    This identity uses accumulating traces. Replacing traces and conventional
    online TD(lambda) are different algorithms and are not claimed equivalent.
    """
    states = np.asarray(states, dtype=int)
    frozen_values = np.asarray(frozen_values, dtype=float)
    targets = lambda_returns(
        rewards, frozen_values[states], gamma, trace_decay, terminated=terminated
    )
    forward = np.zeros_like(frozen_values)
    np.add.at(forward, states[:-1], targets - frozen_values[states[:-1]])
    backward, traces = np.zeros_like(frozen_values), np.zeros_like(frozen_values)
    for time, reward in enumerate(rewards):
        next_value = (
            0.0
            if terminated and time == len(rewards) - 1
            else frozen_values[states[time + 1]]
        )
        delta = reward + gamma * next_value - frozen_values[states[time]]
        advance_trace(
            traces, int(states[time]), gamma, trace_decay, kind="accumulating"
        )
        backward += delta * traces
    return {
        "targets": targets,
        "forward_increment": forward,
        "backward_increment": backward,
        "maximum_absolute_difference": float(np.max(np.abs(forward - backward))),
    }


def main():
    for name, value in (
        ("NUM_RUNS", NUM_RUNS),
        ("NUM_EPISODES", NUM_EPISODES),
        ("MAX_EPISODE_STEPS", MAX_EPISODE_STEPS),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(SEED, bool) or not isinstance(SEED, int) or SEED < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if not np.isfinite(GAMMA) or not 0 <= GAMMA <= 1:
        raise ValueError("GAMMA must lie in [0, 1].")
    if not np.isfinite(ALPHA) or not 0 < ALPHA <= 1:
        raise ValueError("ALPHA must lie in (0, 1].")
    if not np.isfinite(TRACE_DECAY) or not 0 <= TRACE_DECAY <= 1:
        raise ValueError("TRACE_DECAY must lie in [0, 1].")
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "lambda": TRACE_DECAY,
            "td_0_lambda": 0.0,
            "policy": policy,
            "trace_reset": "Every new episode or restarted capped fragment",
            "seed_recipe": {
                "entropy": SEED,
                "method_ids": METHOD_IDS,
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
                    "returns",
                    "tabular_updates",
                    "randomness",
                    "reporting",
                )
            ],
        ],
        project_root=PROJECT_ROOT,
    )
    # Same frozen table and complete trajectory for both algebraic views;
    # repeated state 1 tests accumulation rather than a one-visit special case.
    check = frozen_consistency(
        [1, 2, 1, 3], [0.2, -0.1, 1.0], [0.0, 0.3, -0.2, 0.0], 0.9, 0.7, terminated=True
    )
    if check["maximum_absolute_difference"] > 1e-12:
        raise AssertionError(
            "Frozen forward and accumulating backward increments disagree."
        )
    write_json(output / "frozen_forward_backward.json", check)
    errors, tables, logs, seeds = {}, {}, {}, []
    for method, method_id in METHOD_IDS.items():
        trace_kind = "replacing" if method == "replacing" else "accumulating"
        decay = 0.0 if method == "td_0" else TRACE_DECAY
        errors[method] = np.empty((NUM_RUNS, NUM_EPISODES))
        lengths = np.empty_like(errors[method], dtype=int)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        for run in range(NUM_RUNS):
            action_rng, reward_rng, streams = make_rngs(SEED, run, method_id)
            seeds.append({"method": method, "run_index": run, "streams": streams})
            values = np.zeros(mdp.num_states)
            counts = np.zeros(mdp.num_states, dtype=int)
            for episode in range(NUM_EPISODES):
                state, terminated = mdp.start_state, False
                traces = np.zeros(mdp.num_states)
                episode_length = 0
                for time in range(MAX_EPISODE_STEPS):
                    episode_length += 1
                    action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    # Read the entire target from the pre-update table.
                    delta = (
                        reward
                        + GAMMA * (0.0 if terminated else values[next_state])
                        - values[state]
                    )
                    advance_trace(traces, state, GAMMA, decay, kind=trace_kind)
                    values += ALPHA * delta * traces
                    counts[state] += 1
                    state = next_state
                    if terminated:
                        break
                errors[method][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
                lengths[run, episode] = episode_length
                truncated[run, episode] = not terminated
                last_states[run, episode] = state
            tables.setdefault(f"{method}_values", []).append(values.copy())
            tables.setdefault(f"{method}_counts", []).append(counts.copy())
        for key, value in (
            ("lengths", lengths),
            ("truncated", truncated),
            ("last_states", last_states),
        ):
            logs[f"{method}_{key}"] = value
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        truth=truth,
        policy=policy,
        **tables,
    )
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="TD(lambda): accumulating and replacing state traces",
        metadata={
            "online_algorithm": "Conventional TD(lambda); no true-online equivalence claim",
            "offline_identity": "Frozen values with accumulating traces only",
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "truncations": {
                name: int(logs[f"{name}_truncated"].sum()) for name in errors
            },
            "frozen_identity_maximum_error": check["maximum_absolute_difference"],
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
