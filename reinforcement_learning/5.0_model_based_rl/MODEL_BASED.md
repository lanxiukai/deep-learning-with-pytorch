# PETS and MBPO implementation and evidence

[PETS](1.0_pets.py) and [MBPO](2.0_mbpo.py) are complete independent teaching
units based on companion reading-guide 7.4c sections 1–4. Shared components are
[`ensemble.py`](../../dl_utils/model_based_rl/ensemble.py),
[`planning.py`](../../dl_utils/model_based_rl/planning.py), and
[`mbpo.py`](../../dl_utils/model_based_rl/mbpo.py). Dreamer uses a separate
latent representation and learning route; see [DREAMERV3.md](DREAMERV3.md).

## Task, real data and probability models

Both units use `ContinuousControl`: observation `[position_x, position_y,
velocity_x, velocity_y]`, physical action bounds `[-1,-0.5]..[1.5,1]`, nonlinear
position/velocity dynamics, and reward
`1 - .5*||next_position||² - .05*||next_velocity||² - .02*||action||²`.
Positions outside `[-3,3]` truly terminate. The 30-step collection horizon is
an external cutoff of a continuing task; it preserves bootstrap. Every saved
transition contains the actual successor before reset. Collection boundary
cutoffs are separately marked from environment cutoffs.

Each ensemble has three independently initialized, two-layer 64-wide MLPs.
Each predicts the mean and diagonal log variance of normalized state increments.
Independent per-member bootstrap resamples are refreshed at each fit and saved.
Before each fit, input and delta means/standard deviations use only observed
real training data. Entire trajectory identities with `episode_id % 5 == 0`
are withheld from dynamics losses and normalization, including when a trajectory
is still being collected. All its later observations keep the same role.
The SAC real pool can still use these real transitions; this split is a
**dynamics-model** holdout, not an offline policy-data split.

The loss is half the batch mean of the **sum across state dimensions** of
`squared_normalized_error * exp(-log_variance) + log_variance`.
The log-variance term is retained. A smooth sigmoid parameterization constrains
normalized log variance to `[-8, .5]`; these are declared fixed bounds, while
the state-dependent variance remains learned. Sampling converts means and
variances back to physical delta units before propagating state.

`held_out_nll` is normalized-delta Gaussian NLL with Gaussian and normalization
constants omitted; it is not physical-unit likelihood. `held_out_delta_mse`
is physical-unit state/delta MSE. Diagnostics separately report mean predicted
aleatoric variance and variance across member means. Their sum is the variance
of this specified Gaussian mixture, not a guarantee of calibrated uncertainty
outside real-data coverage. Checkpoints retain all normalization buffers.

Reward and true termination are known analytic task functions. Planning and
synthetic branches never query `transition_fn`; that function belongs to real
environment stepping and independent transition audits. A learned reward model
is unnecessary in this declared task.

## PETS control and matched-model shooting

The learner collects 90 legal random-action steps, then repeatedly plans,
executes only the first action, and reads the next real observation. It refits
the ensemble every 30 real steps, 30 optimizer updates per independent member,
batch size 64, learning rate .001. New data always come from real interaction.
PETS trains under CEM; the final frozen ensemble is shared by both planning
methods in the direct evaluation comparison.

For every candidate, six physical state particles represent the three members
with equal multiplicity. Each particle keeps its member throughout the entire
five-step rollout (**TS-infinity**), while sampling independent conditional
Gaussian noise at every transition. Candidate value is the mean discounted
return across particles, gamma .98. It never chooses the most favorable chance
outcome. Truly terminated particles stop accumulating rewards and making
model calls. The depth limit is a planning cutoff with zero leaf estimate.

CEM maintains a coordinatewise Gaussian over the full five-action sequence.
It samples 16 candidates per iteration, clips to physical bounds, retains four
elites, and uses population/MLE elite variance. Three fixed iterations blend
25% previous parameters with 75% elite estimates. Search variance has a floor
of `.001 * action_half_range²`. The initial mean is the action midpoint and
initial variance is `action_half_range²`. No warm start is used. The output
is the first action of the final search mean, followed by real replanning.
This is an explicit clipped-Gaussian teaching choice; the author CEM uses
truncated-normal boundary handling and an optional variance stopping rule.

Random shooting evaluates 48 candidates in one batch under that **same frozen
ensemble**, horizon and particle definition. Both methods therefore permit
`16*3*6*5 = 1,440` particle-model samples per real decision. With no early
termination, CEM uses 45 batched member forwards and shooting uses 15; equal
particle samples do not imply equal batched invocation overhead. Actual costs,
candidate counts, particle starts and planning iterations are recorded.
Independent random-action and analytic-expert references use no learned model.
No actor is trained for PETS and deployment still pays planning cost.

## MBPO and the complete SAC base

The no-model baseline `k=0` and MBPO `k=1,3` use identical initial actor/critic
distributions, real budgets, 90-step random warmup, batch size 64 and one SAC
update per real step beginning at step 90. All receive 630 real transitions,
including 30 actual resumed steps, giving 541 SAC/actor/temperature/target
updates per run. Model-enabled methods additionally fit three members every
30 real steps, 20 member updates each, and pay the corresponding computation.
`k=0` never trains or queries dynamics and never consumes model transitions.

At every eligible real step, MBPO draws 16 actual real-pool predecessor states.
The current stochastic actor supplies bounded physical actions. Each synthetic
transition samples a member and its conditional Gaussian successor, computes
known physical reward/termination, and records its real origin index and
branch depth. Members may change across model steps in this MBPO sampler;
it is separate from PETS TS-infinity. True termination removes a branch;
otherwise the declared maximum depth ends the sampling fragment and preserves
value bootstrap. No synthetic transition enters dynamics fitting.

The model pool is fully cleared after every model refit. Samples retain birth
real-step, origin index, depth and generation. The allowed age is less than
30 real steps; the entry checks the age actually sampled by SAC. With models
enabled, every batch contains exactly 32 real and 32 synthetic transitions,
sampled with replacement if necessary. `k=0` takes all 64 from the real pool.
This fixed short-retention rule replaces the reference's configurable
multi-epoch model retention; its extra bias/cost is explicit.

SAC uses the shared bounded squashed Gaussian actor, twin current critics,
exact initialized frozen target copies and automatic temperature. Critic
targets use the target twin minimum and successor entropy, with mask
`1-terminated`; actor updates freeze critic weights while preserving `dQ/da`.
Gamma is .98, target EMA is .01 per completed SAC update, actor/temperature
learning rates are .0003 and critic learning rate is .001. Critic gradient norm
is capped at 10. The environment-unit joint log density includes every action
coordinate and affine scale. Its target entropy is
`-action_dim + sum(log(action_half_range))`.

Temperature loss is the shared core's
`-exp(log_alpha)*(detached_logp_env + target_entropy_env)`, with actor/critic/
temperature optimizers separated. The fixed older MBPO author code uses the
log-alpha surrogate; the chosen complete SAC base follows companion 7.3e and
records this difference. There is no target actor and no actor gradient through
the dynamics. Real deployment calls only the SAC actor, without model planning.

## Checkpoints, cost and actual runs

Both entries write unique `output/reinforcement_learning/model_based/...`
directories. Source/config/runtime, per-transition real logs, all synthetic
logs and origins, model diagnostics, losses, bootstrap indices, independent
episode results and plots are retained. `model_samples` counts generated
particle/branch transitions; `model_forward_calls` counts their actual batched
member invocations. `model_updates` separately counts likelihood forwards and
optimizer steps; diagnostic forwards and all overhead are included in reported
training wall time. Real, model and gradient budgets are distinct.

At 600 real steps the collector marks a cutoff if needed, saves every ensemble
member and optimizer, normalization, real/model replay, counters, histories,
bootstrap identities, local NumPy/Torch generators and global RNG state.
Fresh objects load `training.pth`, begin a new explicitly seeded episode, and
perform 30 more real steps plus actual resumed updates. `final.pth` is loaded
again for independent original-environment evaluation. This is a collector/
episode boundary contract; no live environment snapshot is saved and no
arbitrary-step, uninterrupted-trajectory equivalence is claimed.

Two default seeds (17,31) ran completely on CPU with one Torch thread:

| Unit / frozen policy | Mean real evaluation return | Additional evidence |
|---|---:|---|
| PETS CEM | 28.1725 | Same-model shooting comparison; 630 real steps per seed |
| Random shooting | 27.9942 | Same frozen PETS ensemble; same nominal particle-sample cap |
| Random action reference | 9.4802 | No model or expert data |
| Analytic expert reference | 28.5270 | Reference only; not used as PETS training labels |
| No-model SAC | 20.9294 | Initial mean -15.3152; 541 complete SAC updates per seed |
| MBPO k=1 | 20.8909 | Initial mean -15.3152; 8,656 model samples per seed |
| MBPO k=3 | 19.7532 | Initial mean -15.3152; 25,848 / 25,892 model samples |

PETS final held-out physical delta MSE was `7.20e-6` / `1.81e-5`.
Each seed made 19 refits and 1,710 member updates, including 90 updates after
fresh restoration; training took approximately 6.6 seconds. Its training
planning used 777,600 particle-model samples and 24,300 batched member calls
per seed. Frozen evaluation cost is saved separately.

MBPO made 1,140 member updates per model-enabled seed, including 60 resumed
member updates and 30 resumed SAC updates. Its maximum sampled model age was
29. Approximate training times were 1.6 / 3.3 / 4.6 seconds for k=0 / 1 / 3,
including model cost where applicable. These short runs show learning versus
initial actors, but **do not show an MBPO advantage over SAC**, nor establish a
significant CEM advantage over shooting. Two seeds describe these selected
tasks; no benchmark ranking or paper-scale reproduction is claimed. Longer
training, calibrated out-of-distribution uncertainty and MuJoCo-scale trials
have not been run.

Actual artifact audits verified all 5,040 real transitions against independent
physical task calculations, saved normalization against only real training
rows, every synthetic root against real replay, known model rewards/endings,
branch depth limits and replay ages. Ten focused tests cover exact variance
likelihood, uncertainty decomposition, fixed TS-infinity members, averaging
chance outcomes, terminal pruning, CEM MLE variance/floors, model-pool refresh,
true-dynamics exclusion from planning, full checkpoint reload and real resumed
PETS/MBPO/SAC updates:

```bash
uv run --locked --no-sync pytest -q tests/test_model_based_rl.py
```

## Fixed first-party implementation mapping

| Formal source responsibility | Local implementation |
|---|---|
| PETS `act`, `_compile_cost`, `_predict_next_obs`, TSinf | [1.0 entry](1.0_pets.py), [particle scoring](../../dl_utils/model_based_rl/planning.py), [probability ensemble](../../dl_utils/model_based_rl/ensemble.py) |
| CEM elite distribution update and rolling physical action | `plan_action`, `cem_update`, explicit population variance, fixed smoothing/floor and first-action execution |
| MBPO `_train_model` from real data | [2.0 entry](2.0_mbpo.py): only real-pool tensors enter NLL and normalization |
| MBPO `_rollout_model` and terminal filtering | Explicit branch loop, real origins, member/noise sampling and alive mask |
| MBPO `_training_batch` and retention | Exact fixed-ratio concatenation and [age-labelled model replay](../../dl_utils/model_based_rl/mbpo.py) with full scheduled clearing |
| Full SAC and recovery | Shared [networks](../../dl_utils/deep_rl/networks.py), [targets](../../dl_utils/deep_rl/targets.py), [replay](../../dl_utils/deep_rl/replay.py), [checkpoint I/O](../../dl_utils/deep_rl/checkpointing.py), with all losses and update order visible in 2.0 |

The fixed sources read for this implementation are PETS
[`MPC.py` at `77fd8802cc30b7683f0227c90527b5414c0df34c`](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/controllers/MPC.py),
the same commit's
[`cem.py`](https://github.com/kchua/handful-of-trials/blob/77fd8802cc30b7683f0227c90527b5414c0df34c/dmbrl/misc/optimizers/cem.py),
and MBPO
[`mbpo.py` at `ac694ff9f1ebb789cc5b3f164d9d67f93ed8f129`](https://github.com/jannerm/mbpo/blob/ac694ff9f1ebb789cc5b3f164d9d67f93ed8f129/mbpo/algorithms/mbpo.py).
These references supply algorithm contracts rather than imported TensorFlow
training wrappers. The bounded-variance parameterization, small network/profile,
known rewards, fixed branch lengths and retention choices are declared here;
the implementation does not claim exact official benchmark configuration.
