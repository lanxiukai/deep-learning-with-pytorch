# Goal-conditioned TD3 and hindsight experience replay

The [comparison entry](1.0_td3_her.py) runs full goal-conditioned TD3 with HER
disabled and enabled. The architectures, real interaction budgets and gradient
update budgets match. HER changes sampled goal labels; it does not add a new
network or multiply the number of learner updates.

Run from the repository root using the existing CPU environment:

```bash
uv run --locked --no-sync python reinforcement_learning/6.0_goal_conditioned_rl/1.0_td3_her.py
```

Configuration is at the top of the entry. `main()` exposes original-goal
collection, episode storage, future-goal sampling, smoothed twin-Q targets,
critic updates, delayed actor/target updates, full checkpoint recovery, and
independent evaluation. No dataset download or additional dependency is needed.

## Task and goal semantics

The deterministic [goal environment](../../dl_utils/goal_conditioned_rl/environments.py)
has physical state `(position, velocity, remaining_fraction)`. The actor and all
critics receive this state concatenated with the requested scalar goal. Initial
position is uniform in `[-0.2, 0.2]`, velocity is zero, and original requested
goals are uniform in `[-0.8, 0.8]`, independently of initial position.

An action in `[-1,1]` applies the following physical update:

$$
v_{t+1}=0.75v_t+0.25a_t,
\qquad x_{t+1}=x_t+0.1v_{t+1}.
$$

Goals do not affect this transition. The reward is 0 when the successor
position is within 0.08 of the desired goal and -1 otherwise. **Success does
not terminate.** The episode truly ends after 30 transitions; remaining time
is part of the physical state. The learner can therefore distinguish identical
positions with different time to reach and maintain a goal.

Optional physical failure bounds and earlier external cutoffs are implemented
and tested. Physical failure and the true horizon terminate; an external cutoff
retains continuation value. Goal-dependent success is recomputed after HER,
but it does not change these physical/time ending rules. The default comparison
uses complete fixed-horizon episodes without either optional early boundary.

The goal representation is a real position. HER goals may be any position
actually achieved in the sampled episode, including positions outside the
original requested-goal sampling interval. Evaluation continues to sample only
the original `[-0.8,0.8]` distribution. Hindsight-goal success is not reported as
original-task success. A physically failed endpoint can be a future label;
physical failure still terminates its corresponding transition.

## Future replay and unchanged TD3

[`GoalEpisodeReplay`](../../dl_utils/goal_conditioned_rl/replay.py) stores raw
physical states, executed actions, original goal, original rewards and physical
boundary flags. Raw arrays are immutable inside replay. For a transition at
time `t`, future HER chooses an achieved state index uniformly from
`t+1, ..., T` of that same episode, including its real final successor. It
replaces the goal in both current and successor network inputs, then recomputes
reward, success, termination and cutoff identities from the new goal and the
unchanged physical/time records.

With `replay_k=4`, each sampled transition is relabeled with probability
`4/(1+4)=0.8`; the remaining 20% retain original goals in expectation. Both
actual sample counts are saved. `replay_k=0` is the direct TD3 baseline.
Episode/time sampling and goal relabeling have separate RNG streams, so future
goal draws do not advance the raw-transition sampling stream.

The entry reuses existing
[bounded actors and twin critics](../../dl_utils/deep_rl/networks.py),
[target and gradient primitives](../../dl_utils/deep_rl/targets.py), and
[full checkpoint I/O](../../dl_utils/deep_rl/checkpointing.py). It creates no
second TD3 learner class. Each critic update uses the minimum of two frozen
target critics, with the same relabeled goal in the target actor and critics.
The actor uses the first current critic, with critic parameters frozen while
retaining its derivative with respect to the actor's action.

Behavior exploration and target smoothing are different Gaussian streams.
Both default standard deviations are 0.2 of an action half-range. Target noise
is clipped to 0.5 of the half-range before the target action is clipped to the
environment bounds. In this one-dimensional task the half-range is 1, so those
numbers also equal physical action units. Actors and all targets update once
per two critic gradient updates, followed by parameter EMA with tau 0.005.
Gamma is 0.98; actor/critic Adam learning rates are both `3e-4`.

The shared CPU networks use two 64-unit tanh hidden layers. This is a small
teaching configuration, distinct from the author's 256-unit ReLU network;
the full twin-Q, target smoothing, delayed update and gradient mechanisms remain.

## Fixed comparison and recovery

Default methods use seeds 0 and 1, with the same initial network weights and
the same initial-state/original-goal episode seeds for each method. Each run has
3000 real transitions, 300 uniform prefill actions, and 2700 critic gradient
updates. Delayed actor and target updates each occur 1350 times. Both methods
use the same batch size 64. These are fixed settings; no hyperparameter search
or seed selection is performed.

At real step 1500 the entry saves all four networks, both optimizers, raw episode
replay, local/global RNG states, update counters and histories. It creates fresh
objects, restores them and performs 1500 further critic updates within the same
3000-step budget. Final loading is checked against the original policy on fresh
original-goal evaluation episodes. `RESUME_FROM` can select an existing complete
episode checkpoint. Environment state is not saved, so arbitrary mid-episode
step-equivalent continuation is not claimed.

Noise-free frozen policies are evaluated on 30 original-goal episodes at each
fixed checkpoint. The entry records undiscounted return, ever-success, final
success, final distance, requested goals, initial states, lengths and ending
flags. Ever reaching a goal and maintaining it until the horizon answer
different questions, so both success metrics remain visible. Evaluation
trajectories never enter training replay. Additional post-load evaluation uses
a separate set of original goals.

Each invocation preserves a new directory under
`output/reinforcement_learning/td3_her/`, including:

- `config.json`, `runtime.json`, `source/`: fixed recipe, seed construction and
  portable source evidence.
- Per method/seed: `boundary_training.pth` and `training.pth`, complete replay
  and learning state; `updates.json`, `training_episodes.json`, `evaluations.json`,
  `loaded_evaluation.json`, and critic loss figure.
- Original-goal success and return raw NPZ, per-run CSV, descriptive summary
  JSON and PNG reports; `results.json` with all budgets, recovery counts,
  relabel proportions and wall time. Run dispersion is not a confidence interval.

## Theory, fixed references and verification

The companion theory is `7.4d-goal-her.md` and `7.3d-ddpg-td3.md`; evaluation
follows `7.5-rl-data-and-evaluation.md`. These are read-only references and are
not runtime dependencies.

The future sampling rule follows the
[OpenAI HER sampler at `ea25b9e8`](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/her/her_sampler.py).
The TD3 mechanisms were checked against
[the author's fixed `TD3.py`](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py).
The original [HER paper](https://arxiv.org/abs/1707.01495) uses an off-policy
base; TD3 plus HER is the explicit teaching combination here. The deterministic
environment avoids claiming unbiased hindsight labels in arbitrary stochastic
environments.

| Contract | Verification |
|---|---|
| Goals change rewards, not physical dynamics | Paired environment transitions with different goals |
| Success continues until the true horizon | Successful zero-action episode; full horizon remains visible |
| Future index includes only same-episode `t+1..T` | Disjoint-position episodes, immediate/final future checks |
| Current and successor goals both change | Direct sampled tensor comparisons |
| Raw states/actions/goals remain unchanged | Full raw-data comparisons before and after sampling |
| Rewards use the successor achieved goal | Hand-checkable immediate-future success versus later-future failure |
| Failure/cutoff masks survive successful relabeling | Direct sampled physical-failure and external-cutoff cases |
| Original-goal fraction remains represented | Zero-k and measured 80% relabel sampling checks |
| TD3 actor retains Q action gradients | Frozen-critic actor backpropagation test |
| Target smoothing is separate and detached | Exact clipped-noise/bounded target-action test |
| Targets, optimizers, replay and RNG restore | Full shared checkpoint round trip with exact next draws |
| Delayed updates and actual resumed training | Short real-environment entry executions for delays 2 and 3 |
| Evaluation uses original fresh goals | Saved goal ranges, paired original goals and full episode lengths |

The local tests are `tests/test_goal_conditioned_rl.py`:

```bash
uv sync --locked --extra test
uv run --locked --no-sync python -m pytest -q tests/test_goal_conditioned_rl.py
```

Small exact fixtures establish mechanisms and boundary semantics. The default
real-environment comparison establishes execution and limited learning evidence;
it does not claim paper-scale reproduction or general HER superiority.

## Executed CPU comparison

The fixed default run is retained at
`output/reinforcement_learning/td3_her/20261111T112402.393526Z/`.
All four method/seed runs completed in 31.46 seconds total. Every run collected
3000 real training transitions, performed 2700 critic updates and 1350 delayed
actor/target updates, restored fresh objects at step 1500, and then executed
1500 resumed critic updates. Each also used 6300 separate evaluation transitions.

The loaded policy's separate original-goal set gives:

| Method | Seed | Final success | Ever success | Mean undiscounted return |
|---|---:|---:|---:|---:|
| Original-goal TD3 | 0 | 0.0000 | 0.5000 | -29.0333 |
| Original-goal TD3 | 1 | 0.0000 | 0.4000 | -29.2333 |
| TD3 + HER | 0 | 0.0333 | 0.0667 | -28.7667 |
| TD3 + HER | 1 | 0.0333 | 0.1000 | -28.8000 |

These are weak short-budget policies. The fixed-checkpoint curves do not show
stable learning improvement; the slightly higher HER final success coincides
with lower ever-success. This does not establish a general HER advantage or a
solved goal task. No tuning or seed removal was used to change this outcome.

HER used 138,153 and 138,147 hindsight labels, with 34,647 and 34,653 original
labels retained: about 79.95% hindsight, without extra optimizer updates. The
11 focused tests passed. The artifact audit verifies all 12,000 collected raw
transitions against deterministic dynamics and original rewards, reconciles
delayed/recovery counts, checks finite model/loss values, confirms paired
original evaluation goals, and finds every source snapshot unchanged. Both
post-load evaluations exactly match their pre-load policies. See `audit.json`
and `results.json` in the run directory; longer training has not been performed.
