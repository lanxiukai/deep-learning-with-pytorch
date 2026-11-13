# Deep reinforcement-learning core

Four runnable CPU entries cover the complete selected value, policy-gradient,
PPO and continuous-control mechanisms. Small custom tasks keep collection,
targets, gradients, saving, resumption and independent evaluation inspectable.
These are mechanism experiments, not CartPole/Pendulum benchmark reproductions.
Use the existing locked root environment; no dataset or new dependency is needed.

The theory alignment below uses read-only `ai-notebooks` commit
`2367d4b7a05e7ee127c70ce424f3dcd1db4ca339`.

| Entry | Algorithms / increments | Read-only theory |
|---|---|---|
| [1.0 DQN](1.0_dqn.py) | DQN, Double DQN; independently configured dueling and proportional PER | 7.3a; first-party extensions below |
| [2.0 policy gradient](2.0_policy_gradient.py) | REINFORCE, prior learned baseline, online one-step advantage Actor–Critic | 7.3b |
| [3.0 PPO](3.0_ppo.py) | Frozen-snapshot GAE and PPO-Clip | 7.3c |
| [4.0 continuous control](4.0_continuous_control.py) | Single-Q DDPG, full TD3, twin-Q SAC with automatic temperature | 7.3d / 7.3e |

For the policy branch, first read the categorical and diagonal-Gaussian score
interfaces in 7.3b section 1.3. Policy gradient does not require the DQN branch;
the common function-approximation prerequisites are 7.2g sections 1 and 2.1,
with deeper stability arguments read when needed. The standalone PG/PPO entries
use categorical balance policies. Bounded-Gaussian PPO already appears in
[GAIL](../3.0_imitation_learning/2.0_gail.py); the Gaussian foundation does not
add a separate continuous PG/PPO entry. SAC then introduces the bounded action
transform and pathwise critic gradient.

Run from the repository root, for example:

```bash
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/1.0_dqn.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/2.0_policy_gradient.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/3.0_ppo.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/4.0_continuous_control.py
```

Edit the entry constants before running. Each entry shows collection, network
forward passes, target/loss construction, optimizer order, target synchronization
and evaluation. Shared modules contain primitives, not a Trainer or whole-run
wrapper. Numbered scripts never dynamically import one another.

## Tasks and common interfaces

[`DiscreteBalance`](../../dl_utils/deep_rl/environments.py) has three force
actions and float32 observations `[position,velocity,remaining_task_fraction]`.
The time feature makes its finite horizon Markov. Failure or the true task
horizon terminates; an optional earlier external cap truncates. Default training
uses complete true-task episodes for REINFORCE.

[`ContinuousControl`](../../dl_utils/deep_rl/environments.py) has observations
`[position_x,position_y,velocity_x,velocity_y]` and force bounds
`[-1,-0.5]..[1.5,1]`. Position/velocity follow nonlinear sine-force dynamics;
the reward is `1 - .5*||next_position||² - .05*||next_velocity||² - .02*||action||²`.
Position magnitude above three truly terminates. The default 60-step horizon
is an external cutoff in a continuing task, so critic targets bootstrap there.
An explicit clipped PD expert supports independent task validation and later
demonstration collection. Vectorized `reward_fn`, `termination_fn` and
`transition_fn` have the same semantics as actual environment steps.

All environments use `reset(seed=None)->float32_observation` and
`step(action)->(real_next_observation,reward,terminated,truncated,info)`.
They never auto-reset and reject stepping after an end. Replay retains the
real endpoint before a reset. Collector cutoffs at checkpoint/resume or final
sampling boundaries are saved separately from environment truncation and
included in the replay/GAE boundary mask; they still retain bootstrap.

## Policy distributions and gradient paths

The shared bounded Gaussian actor outputs a mean and a log standard deviation
`ell`, with `sigma=exp(ell)`. It samples a latent `u=mu+sigma*epsilon`, then applies
the affine tanh action transform. Its likelihood sums all action dimensions into
one joint environment-unit log density `[B,1]`, including both tanh and affine
Jacobians.

| Use | Shared interface | Differentiation convention |
|---|---|---|
| Standalone PG/PPO | `CategoricalActor.distribution` | Recorded action is fixed when evaluating its log probability |
| Squashed-Gaussian BC/IQL and GAIL's PPO ratio | `log_prob(observations, fixed_actions)` | Dataset/rollout actions are fixed; differentiate the density parameters |
| SAC/CQL actor | `sample(observations)` | Fresh reparameterized actions retain the critic's action gradient and the transformed-density gradient |

For a score objective, the caller supplies a detached sample, for example
`log_prob(obs, sampled_action.detach())`; `log_prob` itself preserves autograd
links in its inputs. GAIL fixes recorded actions for its PPO likelihood ratio;
its entropy regularizer uses a separate fresh current-policy sample.

The [generative-policy Gaussian BC](../7.0_generative_policies/README.md) instead
fits a fixed-variance Gaussian likelihood through its scaled MSE objective and
deploys a bounded mean; it is distinct from this affine-tanh policy family.

Bounding only a Gaussian's mean, clipping a sampled Gaussian command, and
applying an invertible tanh transform define different policy distributions.
A raw-Gaussian policy can retain its unclipped sample for the likelihood and
treat execution clipping as an environment operation; evaluating the clipped
command under the raw Gaussian is not the executed-action density. This shared
actor models the affine tanh distribution. It does not substitute that family
for Dreamer's mean-bounded continuous Gaussian; the selected
[Dreamer lesson](../5.0_model_based_rl/DREAMERV3.md) uses discrete actions.
At numerical action endpoints, `log_prob` clamps the inverse-tanh input as a
declared finite-precision approximation, rather than modeling clipping point
masses.

## Mechanism conventions

- DQN targets stop gradients and copy the online network at initialization.
  Replay mixes experience from different times and targets delay moving-bootstrap
  feedback; these mechanisms do not give nonlinear off-policy control a general
  convergence guarantee.
  DDQN selects the successor action with the online values and evaluates it
  with the target values. Hard copies count learner updates, including resumed
  updates. Dueling aggregates `V + A - mean(A)` over every action.
- Proportional PER uses `p_i=abs(TD_error_i)+epsilon`, probabilities proportional
  to `p_i**alpha`, and `(N*P_i)**(-beta)` weights normalized by the **replay-global**
  maximum. Beta anneals to one; detached sampled TD errors refresh priorities.
  The small teaching buffer uses an explicit O(N) probability vector rather
  than claiming sum-tree performance.
- REINFORCE sums `gamma**t * G_t * log_pi` within an episode. The learned baseline
  uses predictions from before the current episode's value fit; actor weights
  are frozen before fitting that episode. A2C instead updates online with a
  one-step old-critic signal. Both actor objectives retain the outer time weight.
- GAE uses `1-terminated` for bootstrap and
  `1-(terminated or truncated)` for residual propagation. PPO fixes old log
  probabilities, old values, raw advantages and value labels for all epochs.
  Only actor advantages are standardized. Its declared surrogate uniformly
  weights collected transitions, rather than claiming exact initial-state
  discounted weighting. Positive and negative advantages use the same minimum
  clipped objective, with matched scalar shapes to avoid accidental broadcasting.
- DDPG has one current Q and one target Q. TD3 has two independent Q functions,
  clipped target-action noise, and actor/target updates delayed by the **critic
  update count**. Behavior noise and target noise use different random sources
  and scales. TD3 actor loss uses Q1; its target uses the smaller target Q.
  Taking the minimum subtracts half their absolute difference from their mean,
  without guaranteeing a true-value lower bound. Each target-noise draw samples
  the smoothed action-neighborhood target described in 7.3d section 4.2; it
  does not preserve the original no-noise deterministic-policy Bellman target.
- SAC uses the current reparameterized actor, twin target Q and successor entropy,
  with no target actor or separate V network. The stable tanh Jacobian and every
  affine action scale enter the joint environment-unit log density `[B,1]`.
  The normalized target entropy `-action_dim` translates to environment units as
  `-action_dim + sum(log(action_half_range))`. Temperature minimizes the declared
  exponential-multiplier objective using detached pre-actor-update log densities.
  The fixed-policy contraction and ideal per-state soft-improvement arguments
  in 7.3e section 2 require their stated assumptions. Approximate critics, finite
  replay-based actor updates and a changing learned temperature do not inherit
  a monotonic policy-improvement guarantee.
- Actor updates freeze critic parameters while preserving Q's action derivative.
  All target branches are frozen. EMA uses the caller's explicit tau and update
  clock. Pure MLPs have no dropout or running normalization; evaluation explicitly
  selects greedy/zero-noise/tanh-mean rules and uses eval mode.

The extra specifications are pinned to the first-party
[dueling paper v3, equation 9](https://arxiv.org/html/1511.06581v3#S3) and
[PER paper v4, sections 3.3–3.4 and Algorithm 1](https://arxiv.org/html/1511.05952v4#S3).
The implementations retain these mechanisms while reducing network/data scale;
they do not import third-party agents or assert paper-scale scores.

## Data reuse and update clocks

Following 7.3e section 6, UTD counts critic optimizer updates per new real
environment transition. One joint twin-Q update counts once. Actor, target and
temperature updates have separate clocks. For batch size `B` and UTD `G`,
`G*B` counts replay draws per new transition, including repeated draws; it does
not count unique transitions or independent observations.

The continuous entry performs one eligible critic update per new transition
after replay warmup. Its default complete run records 6,120 real transitions
and 5,865 joint critic updates, giving whole-run UTD `5865/6120` (about 0.9583).
Batch size 64 gives 375,360 replay draws. TD3 performs 2,932 delayed actor and
target updates; the two critics do not double its UTD. Existing records already
preserve these separate counts.

Offline BC/IQL/CQL collect no new training transitions, so this online UTD ratio
is not applicable; their fixed-data and optimizer budgets remain separate.
MBPO's synthetic transitions likewise do not become real-data denominator
entries. REDQ, CrossQ and Scaling CrossQ in the new stability discussion remain
theory comparisons, without new implementations, configurations or coverage
claims here.

## Replay, checkpoints and evaluation

Replay observations are `[B,O]`, continuous actions `[B,A]`, discrete actions
`[B]` int64, and rewards/masks/IS weights `[B,1]`. Replay also returns sampled
indices/probabilities. `terminated` alone suppresses one-step bootstrap.
Rollout records distinguish actual ends, external caps and collector cutoffs.

Each seed first receives an independent initial evaluation. Training writes a
boundary checkpoint, constructs fresh models/optimizers/replay, restores all
state and performs additional real collection/parameter updates. A final
checkpoint is loaded into another fresh set of objects for independent policy
evaluation. Saved state includes online/target weights, optimizers, replay,
local and torch RNG, temperature and update clocks as applicable.

DQN and PG resume at episode boundaries. PPO and continuous algorithms resume
at update boundaries and explicitly reset a new seeded environment. Environment
state is not saved, so these entries **do not claim arbitrary mid-episode exact
continuation**. Independent evaluation never flows back into replay or training.
SAC's deterministic evaluation uses tanh of its Gaussian mean parameter, which
is not generally the expectation after transformation.

Every invocation creates a new directory under
`output/reinforcement_learning/deep_rl/<entry-family>/`, retaining earlier runs:

| Record | Contents |
|---|---|
| `config.json`, `runtime.json`, `source/` | Actual budgets, recipe, seed list, versions and repository-relative source snapshots |
| Per-seed `training.pth`, `final.pth` | Full declared-boundary recovery state and actual resumed-update evidence |
| Per-seed `records.npz` / `rollouts.npz` | Real observations/returns, masks, losses, PPO snapshots and independent evaluation records |
| `training_*`, `evaluation_*`, PNGs | Raw run scores, per-run finals, mean/SD/quantile summaries and figures |
| `protocol.json` | Torch version, exact seed recipe, update/interaction/evaluation counts, wall time, resumed updates and interpretation |

Training returns and independent frozen-policy returns answer different
questions. Undiscounted reward is the displayed control score; discounted
evaluation returns are also retained where the actor objective is discounted.
Continuous evaluation reports the observed finite prefix at the external cap.
Two default training seeds give a small mechanism comparison; within-policy
evaluation episodes are aggregated before cross-seed summaries. Quantile ranges
are descriptive, not confidence intervals. Initial/final reset instances are
independent; limited short runs cannot establish a general algorithm ranking.

## Executed short-run evidence

The default recipes were executed for seeds 7 and 19, including fresh-object
checkpoint reloads, real resumed updates and independent post-load evaluation.
All 24 training runs were retained. The local records report:

| Recipe | Measured post-load control result |
|---|---|
| Five DQN/DDQN/dueling/PER variants | All ten runs improve; final mean rewards per trained seed range from 74.97 to 79.65 |
| REINFORCE, learned baseline and A2C | Both seeds improve in the two MC methods; A2C improves one seed but has no measured gain in the other |
| PPO | Final means 79.42 and 79.35; each loaded run makes 32 resumed minibatch updates |
| DDPG / TD3 / SAC | DDPG finals 46.35/51.74; TD3 56.49/-9.05; SAC 55.16/56.21. The failed TD3 seed remains in the comparison |

These are small custom-task observations, not confidence statements or paper
reproductions. Continuous methods each use 6,120 real transitions and 5,865
critic updates, including 120 after restoration. More demanding tasks, longer
budgets and a larger seed set have not been run in this core demonstration.

## Verification and extension points

Local tests cover environment dynamics/ends, multi-dimensional asymmetric action
density and entropy-unit shifts, PER, DDQN selection, dueling invariance, GAE,
fixed-action score versus reparameterized density gradients, signed PPO clipping,
critic/action gradients, temperature direction, targets,
checkpoint/RNG/optimizer/replay restoration and real short runs of every method:

```bash
uv run --locked --no-sync python -m pytest -q tests/test_deep_rl.py
```

Shared foundations are [networks](../../dl_utils/deep_rl/networks.py),
[replay](../../dl_utils/deep_rl/replay.py),
[targets](../../dl_utils/deep_rl/targets.py),
[checkpoint adapters](../../dl_utils/deep_rl/checkpointing.py), and
[independent evaluation](../../dl_utils/deep_rl/evaluation.py).
PPO primitives support GAIL; SAC supports continuous CQL/MBPO; TD3 supports
goal-conditioned control/HER. Dataset ownership, remaining selected branches
and evidence status are tracked in the
[implementation plan](../IMPLEMENTATION_PLAN.md).
