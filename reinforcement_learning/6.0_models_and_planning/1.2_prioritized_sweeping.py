"""Uniform Dyna-Q and prioritized sweeping on one deterministic maze.

Retained search-control extension, without a separate a9023af curriculum task.
Historical formula reference: 16ff2bc, 7.2f-planning.md section 2.4. Ordinary
Dyna-Q remains the shared classical baseline in 7.2d-mc-td.md section 6.

Uniform Dyna-Q makes a direct real update, then n model backups. Standard
prioritized sweeping queues the real transition residual and performs up to n
model backups, propagating changes through predecessors. Both keep the same
real budget; their actual value updates and model queries are reported separately.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.planning import (
    DeterministicModel,
    PriorityQueue,
    maze,
    model_state,
)
from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/prioritized_sweeping"
NUM_RUNS = 20
REAL_STEPS = 3000
PLANNING_STEPS = 10
ALPHA = 1.0
GAMMA = 0.95
EPSILON = 0.1
PRIORITY_THRESHOLD = 1e-8
SEED = 42
RECORD_EVERY = 50
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    config = {
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "priority_threshold": PRIORITY_THRESHOLD,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained prioritized-sweeping extension; ordinary Dyna-Q is the 7.2d section 6 foundation",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md section 2.4: prioritized sweeping",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,620+method,stream)); action=0,environment=1,planning=2",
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
    curves, costs, streams, metrics = {}, {}, [], []
    for prioritized in (False, True):
        label = "Prioritized sweeping" if prioritized else "Uniform Dyna-Q"
        scores = np.zeros((NUM_RUNS, len(checkpoints)))
        backups = np.zeros_like(scores)
        for run_index in range(NUM_RUNS):
            algorithm_id = 620 + int(prioritized)
            action_rng, environment_rng, stream = make_rngs(
                SEED, run_index, algorithm_id
            )
            sequence = np.random.SeedSequence(
                SEED, spawn_key=(run_index, algorithm_id, 2)
            )
            planning_rng = np.random.default_rng(sequence)
            streams.append(
                {
                    "method": label,
                    "run": run_index,
                    **stream,
                    "planning": sequence.state,
                }
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            model = DeterministicModel(mdp.num_states, mdp.num_actions)
            queue = PriorityQueue(PRIORITY_THRESHOLD)
            state, goals, model_backups, model_queries, real_updates = (
                mdp.start_state,
                0,
                0,
                0,
                0,
            )
            rewards, actions = np.zeros(REAL_STEPS), np.zeros(REAL_STEPS, dtype=int)
            states, terminated = (
                np.zeros(REAL_STEPS, dtype=int),
                np.zeros(REAL_STEPS, dtype=bool),
            )
            for index in range(REAL_STEPS):
                action = int(
                    action_rng.choice(
                        mdp.num_actions,
                        p=epsilon_greedy_probabilities(q[state], EPSILON),
                    )
                )
                next_state, reward, done = mdp.sample(state, action, environment_rng)
                model.observe(
                    state, action, next_state, reward, done, real_step=index + 1
                )
                target = reward + GAMMA * (not done) * q[next_state].max()
                if prioritized:
                    # The sample seeds the queue; its backup is charged to planning.
                    queue.push((state, action), abs(target - q[state, action]))
                else:
                    q[state, action] += ALPHA * (target - q[state, action])
                    real_updates += 1
                for _ in range(PLANNING_STEPS):
                    pair = (
                        queue.pop() if prioritized else model.sample_pair(planning_rng)
                    )
                    if pair is None:
                        break
                    simulated_state, simulated_action = pair
                    successor, simulated_reward, simulated_done = model.transition(
                        *pair
                    )
                    model_queries += 1
                    target = (
                        simulated_reward
                        + GAMMA * (not simulated_done) * q[successor].max()
                    )
                    residual = target - q[simulated_state, simulated_action]
                    if prioritized and abs(residual) <= PRIORITY_THRESHOLD:
                        continue  # Priority became numerically stale after other backups.
                    q[simulated_state, simulated_action] += ALPHA * residual
                    model_backups += 1
                    if prioritized:
                        # A changed Q(s,.) can affect only model predecessors of s.
                        for predecessor in sorted(
                            model.predecessors.get(simulated_state, ())
                        ):
                            predecessor_state, predecessor_action = predecessor
                            successor, predecessor_reward, predecessor_done = (
                                model.transition(*predecessor)
                            )
                            model_queries += 1
                            predecessor_target = (
                                predecessor_reward
                                + GAMMA * (not predecessor_done) * q[successor].max()
                            )
                            queue.push(
                                predecessor,
                                abs(
                                    predecessor_target
                                    - q[predecessor_state, predecessor_action]
                                ),
                            )
                states[index], actions[index] = state, action
                rewards[index], terminated[index] = reward, done
                goals += int(done)
                if (index + 1) % RECORD_EVERY == 0:
                    record = (index + 1) // RECORD_EVERY - 1
                    scores[run_index, record] = goals
                    backups[run_index, record] = model_backups
                state = mdp.start_state if done else next_state
            metrics.append(
                {
                    "method": label,
                    "run": run_index,
                    "real_samples": REAL_STEPS,
                    "real_value_updates": real_updates,
                    "model_backups": model_backups,
                    "model_queries_including_priority_checks": model_queries,
                    "queue_stale_entries_discarded": queue.stale_pops,
                    "goals": goals,
                }
            )
            np.savez_compressed(
                output / f"method{int(prioritized)}_run{run_index:02d}.npz",
                q=q,
                states=states,
                actions=actions,
                rewards=rewards,
                terminated=terminated,
                allow_pickle=False,
                **model_state(model),
            )
        curves[label], costs[label] = scores, backups
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    protocol = {
        "real_interactions_equal": True,
        "model_backups": "at most planning_steps per real action; queue can empty",
        "priority_cost": "all predecessor-model queries reported separately",
        "terminal_mask": "retained in model and every priority/backup",
        "predecessors": "remove obsolete link when a modeled successor changes",
        "queue": "versioned lazy deletion plus residual check at pop",
    }
    save_report(
        output,
        curves,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative goal arrivals",
        title="Prioritized sweeping versus uniform model backups",
        metadata=protocol,
        name="goals",
    )
    save_report(
        output,
        costs,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative model value backups",
        title="Actual planning work at equal real interaction budgets",
        metadata=protocol,
        name="backups",
    )
    print(
        f"Saved prioritized-sweeping records to {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )


if __name__ == "__main__":
    main()
