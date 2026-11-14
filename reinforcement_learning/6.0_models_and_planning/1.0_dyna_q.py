"""Dyna-Q: real Q-learning followed by 0, 5, or 20 learned-model backups.

Current reading at a9023af: 7.2d-mc-td.md section 6. This shared classical
experiment follows one-step tabular control; its directory is a topic grouping.
All methods share the same deterministic 6x9 maze and real interaction budget.
The model stores genuine termination; a goal transition never bootstraps. Saved
Q/model tables and raw interaction records belong to independent full runs.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.planning import DeterministicModel, maze, model_state
from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import exact_policy_value
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/dyna_q"
NUM_RUNS = 20
REAL_STEPS = 3000
PLANNING_STEPS = (0, 5, 20)
ALPHA = 0.5
GAMMA = 0.95
EPSILON = 0.1
SEED = 42
RECORD_EVERY = 50
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    config = {
        "task": "stationary deterministic 6x9 maze",
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "theory_commit": THEORY_COMMIT,
        "theory_sections": "7.2d-mc-td.md section 6: Dyna-Q",
        "theory_reference_role": "Current shared classical experiment after one-step tabular control",
        "seed_recipe": "PCG64 SeedSequence(seed, spawn_key=(run,600+n,stream)); action=0,environment=1,planning=2",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/classical_rl/planning.py"),
        Path("dl_utils/classical_rl/policies.py"),
        Path("dl_utils/classical_rl/randomness.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/classical_rl/tabular.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    mdp = maze()
    checkpoints = np.arange(RECORD_EVERY, REAL_STEPS + 1, RECORD_EVERY)
    curves, streams, totals = {}, [], []
    for planning_steps in PLANNING_STEPS:
        label = f"Dyna-Q: {planning_steps} planning backups"
        scores = np.zeros((NUM_RUNS, len(checkpoints)))
        for run_index in range(NUM_RUNS):
            algorithm_id = 600 + planning_steps
            action_rng, environment_rng, stream = make_rngs(
                SEED, run_index, algorithm_id
            )
            planning_sequence = np.random.SeedSequence(
                SEED, spawn_key=(run_index, algorithm_id, 2)
            )
            planning_rng = np.random.default_rng(planning_sequence)
            streams.append(
                {
                    "planning_steps": planning_steps,
                    "run": run_index,
                    **stream,
                    "planning": planning_sequence.state,
                }
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            model = DeterministicModel(mdp.num_states, mdp.num_actions)
            states, actions = (
                np.zeros(REAL_STEPS, dtype=int),
                np.zeros(REAL_STEPS, dtype=int),
            )
            rewards, terminated = np.zeros(REAL_STEPS), np.zeros(REAL_STEPS, dtype=bool)
            state, goals, model_updates = mdp.start_state, 0, 0
            for index in range(REAL_STEPS):
                action = int(
                    action_rng.choice(
                        mdp.num_actions,
                        p=epsilon_greedy_probabilities(q[state], EPSILON),
                    )
                )
                next_state, reward, done = mdp.sample(state, action, environment_rng)
                # Real experience: standard terminal-masked Q-learning.
                target = reward + GAMMA * (not done) * q[next_state].max()
                q[state, action] += ALPHA * (target - q[state, action])
                model.observe(
                    state, action, next_state, reward, done, real_step=index + 1
                )
                for _ in range(planning_steps):
                    simulated_state, simulated_action = model.sample_pair(planning_rng)
                    successor, simulated_reward, simulated_done = model.transition(
                        simulated_state, simulated_action
                    )
                    target = (
                        simulated_reward
                        + GAMMA * (not simulated_done) * q[successor].max()
                    )
                    q[simulated_state, simulated_action] += ALPHA * (
                        target - q[simulated_state, simulated_action]
                    )
                    model_updates += 1
                states[index], actions[index] = state, action
                rewards[index], terminated[index] = reward, done
                goals += int(done)
                if (index + 1) % RECORD_EVERY == 0:
                    scores[run_index, (index + 1) // RECORD_EVERY - 1] = goals
                state = mdp.start_state if done else next_state
            policy = epsilon_greedy_probabilities(q, 0)
            value = exact_policy_value(mdp, policy, GAMMA)[mdp.start_state]
            totals.append(
                {
                    "planning_steps": planning_steps,
                    "run": run_index,
                    "real_samples": REAL_STEPS,
                    "real_value_updates": REAL_STEPS,
                    "model_backups": model_updates,
                    "goals": goals,
                    "frozen_greedy_start_value": value,
                }
            )
            np.savez_compressed(
                output / f"n{planning_steps}_run{run_index:02d}.npz",
                q=q,
                states=states,
                actions=actions,
                rewards=rewards,
                terminated=terminated,
                allow_pickle=False,
                **model_state(model),
            )
        curves[label] = scores
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", totals)
    save_report(
        output,
        curves,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative goal arrivals",
        title="Dyna-Q: planning budget at a fixed real interaction budget",
        metadata={
            "model": "learned deterministic last-transition table",
            "updates": "one real update then n model updates",
            "terminal_mask": "zero continuation only at genuine goal",
            "metrics": "unsmoothed checkpoint totals",
        },
        name="goals",
    )
    print(f"Saved Dyna-Q records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
