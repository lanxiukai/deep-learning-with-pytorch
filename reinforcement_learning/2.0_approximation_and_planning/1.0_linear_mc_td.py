"""Fit MC and semi-gradient TD on the same walks and check their projections."""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.monte_carlo import sample_prediction_episode
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.classical_rl.tabular_updates import discounted_returns
from dl_utils.classical_rl.value_approximation import episodic_projection_references
from dl_utils.training.experiment_reporting import create_run, save_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/linear_mc_td"
# The five interior states share two weights. Both terminal rows have value zero.
FEATURES = ((0, 0), (1, 0), (1, 0), (0.5, 0.5), (0, 1), (0, 1), (0, 0))
GAMMA = 0.9
STEP_SIZE = 0.04
NUM_EPISODES = 250
NUM_RUNS = 20
SEED = 42


def update_episode(states, rewards, features, mc_weights, td_weights, gamma, step_size):
    """Every visit gives each learner one update in the same chronological order."""
    returns = discounted_returns(rewards, gamma)
    for t, (state, successor, reward, full_return) in enumerate(
        zip(states[:-1], states[1:], rewards, returns, strict=True)
    ):
        x = features[state]
        mc_weights += step_size * (full_return - x @ mc_weights) * x
        # Evaluate the successor with the pre-update weights; only x enters the gradient.
        td_target = reward
        if t + 1 < len(rewards):
            td_target += gamma * (features[successor] @ td_weights)
        td_weights += step_size * (td_target - x @ td_weights) * x


def main():
    features = np.asarray(FEATURES, dtype=float)
    mdp = random_walk(len(features) - 2)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    distribution, mc_reference_weights, td_reference_weights = (
        episodic_projection_references(mdp, policy, features, truth, GAMMA)
    )
    output = create_run(
        OUTPUT_DIR,
        {
            "gamma": GAMMA,
            "step_size": STEP_SIZE,
            "features": features,
            "seed": SEED,
            "runs": NUM_RUNS,
            "episodes": NUM_EPISODES,
            "projection_weighting": "Expected visit frequencies in complete episodes from the same start",
        },
        sources=[
            Path(__file__),
            *(
                Path(f"dl_utils/classical_rl/{name}.py")
                for name in (
                    "monte_carlo",
                    "prediction",
                    "value_approximation",
                    "tabular",
                    "tabular_updates",
                    "dynamic_programming",
                    "experiment_support",
                )
            ),
        ],
        project_root=PROJECT_ROOT,
    )
    histories = {
        method: np.zeros((NUM_RUNS, NUM_EPISODES + 1, features.shape[1]))
        for method in ("MC", "TD(0)")
    }
    lengths = np.empty((NUM_RUNS, NUM_EPISODES), dtype=int)
    for run in tqdm(range(NUM_RUNS), desc="Paired random walks", unit="run"):
        action_rng, transition_rng, _ = make_rngs(SEED, run, 82)
        mc_weights, td_weights = np.zeros((2, features.shape[1]))
        for episode in range(NUM_EPISODES):
            states, rewards = sample_prediction_episode(
                mdp, policy, action_rng, transition_rng
            )
            update_episode(
                states, rewards, features, mc_weights, td_weights, GAMMA, STEP_SIZE
            )
            histories["MC"][run, episode + 1] = mc_weights
            histories["TD(0)"][run, episode + 1] = td_weights
            lengths[run, episode] = len(rewards)

    predictions = {name: weights @ features.T for name, weights in histories.items()}
    errors = {
        name: np.sqrt(
            np.mean((values[..., ~mdp.terminal] - truth[~mdp.terminal]) ** 2, axis=-1)
        )
        for name, values in predictions.items()
    }
    np.savez_compressed(
        output / "estimates.npz",
        mc_weights=histories["MC"],
        td_weights=histories["TD(0)"],
        features=features,
        true_values=truth,
        state_distribution=distribution,
        mc_projection_weights=mc_reference_weights,
        td_fixed_point_weights=td_reference_weights,
        episode_lengths=lengths,
    )
    save_report(
        output,
        errors,
        steps=np.arange(NUM_EPISODES + 1),
        xlabel="Shared complete episodes",
        ylabel="Value RMSE across nonterminal states",
        title="Sampled MC regression and semi-gradient TD(0)",
    )
    references = {
        "MC": features @ mc_reference_weights,
        "TD(0)": features @ td_reference_weights,
    }
    distances = {
        name: np.sqrt(((values - references[name]) ** 2) @ distribution)
        for name, values in predictions.items()
    }
    save_report(
        output,
        distances,
        steps=np.arange(NUM_EPISODES + 1),
        xlabel="Shared complete episodes",
        ylabel="Visit-weighted value RMSE",
        title="Distance to the MC projection and the TD fixed point",
        name="projection_distance",
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
