"""Changing mazes: Dyna-Q versus Dyna-Q+ with a real-time exploration bonus.

Retained extension, without a separate a9023af curriculum task. Historical
formula reference: 16ff2bc, 7.2f-planning.md section 2.4. Ordinary Dyna-Q is
the current shared classical baseline in 7.2d-mc-td.md section 6.

Each maze changes after CHANGE_STEP real actions. Dyna-Q+ initializes untried
actions at observed states as zero-reward self loops, and adds kappa*sqrt(tau)
only during model planning. Model queries never reset the real-action clock.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.planning import DeterministicModel, maze, model_state
from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/dyna_q_plus"
NUM_RUNS = 20
REAL_STEPS = 5000
CHANGE_STEP = 2000
PLANNING_STEPS = 20
ALPHA = 0.5
GAMMA = 0.95
EPSILON = 0.1
KAPPA = 0.001
SEED = 42
RECORD_EVERY = 100
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    config = {
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "change_after_real_step": CHANGE_STEP,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "kappa": KAPPA,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "layouts": ["blocking", "shortcut"],
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained Dyna-Q+ extension; ordinary Dyna-Q is the 7.2d section 6 foundation",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md section 2.4: Dyna-Q+",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,610+2*layout+method,stream)); action=0,environment=1,planning=2",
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
    checkpoints = np.arange(RECORD_EVERY, REAL_STEPS + 1, RECORD_EVERY)
    streams, metrics = [], []
    for layout_index, layout in enumerate(("blocking", "shortcut")):
        original, changed = maze(layout=layout), maze(layout=layout, changed=True)
        curves, rates = {}, {}
        for plus in (False, True):
            label = "Dyna-Q+" if plus else "Dyna-Q"
            scores = np.zeros((NUM_RUNS, len(checkpoints)))
            windows = np.zeros_like(scores)
            for run_index in range(NUM_RUNS):
                algorithm_id = 610 + 2 * layout_index + int(plus)
                action_rng, environment_rng, stream = make_rngs(
                    SEED, run_index, algorithm_id
                )
                sequence = np.random.SeedSequence(
                    SEED, spawn_key=(run_index, algorithm_id, 2)
                )
                planning_rng = np.random.default_rng(sequence)
                streams.append(
                    {
                        "layout": layout,
                        "plus": plus,
                        "run": run_index,
                        **stream,
                        "planning": sequence.state,
                    }
                )
                q = np.zeros((original.num_states, original.num_actions))
                model = DeterministicModel(original.num_states, original.num_actions)
                rewards, actions = np.zeros(REAL_STEPS), np.zeros(REAL_STEPS, dtype=int)
                states, terminated = (
                    np.zeros(REAL_STEPS, dtype=int),
                    np.zeros(REAL_STEPS, dtype=bool),
                )
                state, goals, model_backups, bonus_sum = original.start_state, 0, 0, 0.0
                first_changed_goal = None
                for index in range(REAL_STEPS):
                    mdp = original if index < CHANGE_STEP else changed
                    action = int(
                        action_rng.choice(
                            mdp.num_actions,
                            p=epsilon_greedy_probabilities(q[state], EPSILON),
                        )
                    )
                    successor, reward, done = mdp.sample(state, action, environment_rng)
                    # Real reward remains unmodified for both methods.
                    target = reward + GAMMA * (not done) * q[successor].max()
                    q[state, action] += ALPHA * (target - q[state, action])
                    model.observe(
                        state,
                        action,
                        successor,
                        reward,
                        done,
                        real_step=index + 1,
                        include_untried=plus,
                    )
                    for _ in range(PLANNING_STEPS):
                        simulated_state, simulated_action = model.sample_pair(
                            planning_rng
                        )
                        next_state, simulated_reward, simulated_done = model.transition(
                            simulated_state, simulated_action
                        )
                        bonus = (
                            model.exploration_bonus(
                                simulated_state,
                                simulated_action,
                                real_step=index + 1,
                                kappa=KAPPA,
                            )
                            if plus
                            else 0.0
                        )
                        target = (
                            simulated_reward
                            + bonus
                            + GAMMA * (not simulated_done) * q[next_state].max()
                        )
                        q[simulated_state, simulated_action] += ALPHA * (
                            target - q[simulated_state, simulated_action]
                        )
                        model_backups += 1
                        bonus_sum += bonus
                    states[index], actions[index] = state, action
                    rewards[index], terminated[index] = reward, done
                    goals += int(done)
                    if done and index >= CHANGE_STEP and first_changed_goal is None:
                        first_changed_goal = index + 1 - CHANGE_STEP
                    if (index + 1) % RECORD_EVERY == 0:
                        record = (index + 1) // RECORD_EVERY - 1
                        scores[run_index, record] = goals
                        windows[run_index, record] = rewards[
                            index + 1 - RECORD_EVERY : index + 1
                        ].sum()
                    state = mdp.start_state if done else successor
                metrics.append(
                    {
                        "layout": layout,
                        "method": label,
                        "run": run_index,
                        "real_samples": REAL_STEPS,
                        "real_value_updates": REAL_STEPS,
                        "model_backups": model_backups,
                        "planning_bonus_sum": bonus_sum,
                        "goals_before_change": rewards[:CHANGE_STEP].sum(),
                        "goals_after_change": rewards[CHANGE_STEP:].sum(),
                        "first_goal_steps_after_change": first_changed_goal,
                    }
                )
                np.savez_compressed(
                    output / f"{layout}_{int(plus)}_run{run_index:02d}.npz",
                    q=q,
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    terminated=terminated,
                    allow_pickle=False,
                    **model_state(model),
                )
            curves[label], rates[label] = scores, windows
        protocol = {
            "change_after_real_step": CHANGE_STEP,
            "planning_bonus_only": True,
            "bonus_clock": "elapsed real interactions; planning never refreshes timestamps",
            "untried_model": "Dyna-Q+ only: zero reward nonterminal self loop at observed states",
            "change_semantics": "next real action uses changed maze; learned model is not reset",
        }
        save_report(
            output,
            curves,
            steps=checkpoints,
            xlabel="Real environment interactions per run",
            ylabel="Cumulative goal arrivals",
            title=f"{layout.capitalize()} maze: change after step {CHANGE_STEP}",
            metadata=protocol,
            name=f"{layout}_goals",
        )
        save_report(
            output,
            rates,
            steps=checkpoints,
            xlabel="Real environment interactions per run",
            ylabel=f"Goals in the previous {RECORD_EVERY} real steps",
            title=f"{layout.capitalize()} maze: disjoint-window adaptation",
            metadata=protocol,
            name=f"{layout}_windows",
        )
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    print(f"Saved Dyna-Q+ records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
