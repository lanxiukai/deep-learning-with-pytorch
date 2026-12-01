"""Compare GAE trace decays on CartPole-v1 with a fixed value estimate.

The default demo shows physical failure and time-limit truncation. Failure
masks the successor value. Both endings stop the trace at the reset boundary.
"""

from itertools import cycle, repeat

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.ppo import gae
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/gae"
GAMMA = 0.9
TRACE_DECAYS = (0.0, 0.95, 1.0)
MAX_EPISODE_STEPS = 12
RESET_SEEDS = (7, 8, 9)
VALUE_ESTIMATE = 2.0


def main():
    env = CartPole(max_episode_steps=MAX_EPISODE_STEPS)
    actions, rewards, terminated, truncated, fragment_lengths = [], [], [], [], []
    # Push right, alternate directions, then record one step after resetting.
    for seed, policy_actions in zip(RESET_SEEDS, (repeat(1), cycle((0, 1)), (0,))):
        env.reset(seed)
        start = len(rewards)
        for action in policy_actions:
            _, reward, failed, timed_out, _ = env.step(action)
            actions.append(action)
            rewards.append(reward)
            terminated.append(failed)
            truncated.append(timed_out)
            if failed or timed_out:
                break
        fragment_lengths.append(len(rewards) - start)
    output = create_run(
        OUTPUT_DIR,
        {
            "environment": CartPole.env_id,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "reset_seeds": RESET_SEEDS,
            "fragment_lengths": fragment_lengths,
            "actions": actions,
            "gamma": GAMMA,
            "trace_decays": TRACE_DECAYS,
            "rewards": rewards,
            "value_estimate": VALUE_ESTIMATE,
            "terminated": terminated,
            "truncated": truncated,
        },
        project_root=PROJECT_ROOT,
    )
    values = torch.full((len(rewards),), VALUE_ESTIMATE)
    transitions = (
        torch.tensor(rewards),
        values,
        values,
        torch.tensor(terminated),
        torch.tensor(truncated),
    )
    estimates = []
    for trace_decay in TRACE_DECAYS:
        advantage, value_target = gae(
            *transitions, gamma=GAMMA, trace_decay=trace_decay
        )
        estimates.append(
            {
                "lambda": trace_decay,
                "advantage": advantage.tolist(),
                "value_target": value_target.tolist(),
            }
        )
    write_json(output / "estimates.json", estimates)

    print(
        f"{CartPole.env_id} with a {MAX_EPISODE_STEPS}-step demo limit, "
        f"reward 1, V(s) = {VALUE_ESTIMATE:g}, gamma = {GAMMA:g}."
    )
    print("Termination masks V(next). Either end flag stops the trace across reset.")
    print(
        "Fragment Step Terminated Truncated V(next) used"
        + "".join(f"  A(λ={decay:.2f})" for decay in TRACE_DECAYS)
    )
    start = 0
    for fragment, length in enumerate(fragment_lengths, start=1):
        for step in range(max(0, length - 2), length):
            index = start + step
            bootstrap = 0.0 if terminated[index] else VALUE_ESTIMATE
            print(
                f"{fragment:8} {step + 1:4} "
                f"{terminated[index]!s:>10} {truncated[index]!s:>9} {bootstrap:12.1f}"
                + "".join(f"{row['advantage'][index]:11.3f}" for row in estimates)
            )
        start += length
    print(output)
    return output


if __name__ == "__main__":
    main()
