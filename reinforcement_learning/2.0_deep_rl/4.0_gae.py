"""Compare GAE trace decays on fixed transitions with termination and truncation."""

import torch

from dl_utils.deep_rl.gae import gae
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/gae"
GAMMA = 0.9
TRACE_DECAYS = (0.0, 0.95, 1.0)

# Each next value is the critic prediction at the actual successor, before a reset.
REWARDS = (0.0, 1.0, 0.5, -0.25, 2.0)
VALUES = (0.2, 0.5, -0.4, 0.1, 0.3)
NEXT_VALUES = (0.5, 0.6, 0.1, 0.8, -0.1)
TERMINATED = (False, True, False, False, True)
TRUNCATED = (False, False, False, True, False)


def main():
    output = create_run(
        OUTPUT_DIR,
        {
            "gamma": GAMMA,
            "trace_decays": TRACE_DECAYS,
            "rewards": REWARDS,
            "values": VALUES,
            "next_values": NEXT_VALUES,
            "terminated": TERMINATED,
            "truncated": TRUNCATED,
        },
        project_root=PROJECT_ROOT,
    )
    transitions = tuple(
        torch.tensor(column)
        for column in (REWARDS, VALUES, NEXT_VALUES, TERMINATED, TRUNCATED)
    )
    estimates = []
    print("lambda   advantages at successive time steps")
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
        print(
            f"{trace_decay:>6.2f}   "
            + "  ".join(f"{a: .4f}" for a in advantage.tolist())
        )
    write_json(output / "estimates.json", estimates)
    print(output)
    return output


if __name__ == "__main__":
    main()
