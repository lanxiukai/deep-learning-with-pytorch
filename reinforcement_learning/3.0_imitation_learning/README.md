# Behavior cloning and PPO-GAIL

These CPU lessons compare direct supervised imitation with interactive
occupancy matching on the same immutable expert trajectories and bounded
Gaussian actor capacity. The theory correspondence is `reading-guide` 7.4a;
PPO/GAE and continuous action densities follow 7.3c/7.3e.

```bash
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/0.0_prepare_expert.py
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/1.0_bc.py
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/2.0_gail.py
```

Run from the repository root. The existing environment includes all runtime
dependencies. Constants and explicit collection/loss/update loops are in the
numbered entries; imports never start a run. Shared neural, distribution, GAE,
checkpoint and reporting components are reused from the deep core.

## One fixed expert source

[0.0](0.0_prepare_expert.py) uses the shared
[`ContinuousControl` analytic PD expert](../../dl_utils/deep_rl/environments.py)
to collect 80 complete 60-step trajectories once. The immutable dataset lives
at `data/reinforcement_learning/expert_control_v1` and contains 4,800 transitions.
Its 56/12/12 training/validation/test trajectory split prevents adjacent-state
leakage; normalization fits the 56 training trajectories only. Raw physical
actions, true successors, both end flags, source configuration, reset seeds
and actual expert returns are retained. Existing datasets are reused without
being overwritten. Neither learner makes additional expert queries.

Both methods use the same state/action units and a two-layer width-64 bounded
Gaussian policy. Observation statistics are fixed buffers inside
[`NormalizedGaussianPolicy`](../../dl_utils/offline_rl/policies.py), so a loaded
actor does not depend on the dataset directory for deployment. Actions use
the physical asymmetric bounds `[-1,-0.5]..[1.5,1]`. Joint densities include the
tanh and affine Jacobians across both dimensions. Exactly clipped dataset
actions use the declared numerical inverse-tanh clamp of `1e-6`.

## Behavior cloning

[1.0](1.0_bc.py) fits the expert actions by negative joint log likelihood,
using only the train split. Its 600 updates are followed by a checkpoint
reload into fresh objects and 20 actual resumed updates. Validation likelihood
is reported only as a held-out diagnostic; it selects neither the checkpoint
nor hyperparameters. Closed-loop evaluation uses the loaded actor's tanh-mean
rule in independent environments. Low action loss is not a substitute for
that control measurement.

## Adversarial imitation with PPO

[2.0](2.0_gail.py) starts from a random actor, without a BC warm start. Its
explicit stages are:

1. Freeze the current actor/value versions and collect a real rollout with
   executed physical actions, old joint log probabilities and real endpoint
   values/masks.
2. Fit the discriminator with balanced expert/current-policy batches:
   expert label 1, policy label 0. Expert observations and actions use the same
   fixed transforms as policy observations/actions.
3. Freeze that discriminator version and compute
   `softplus(logit) = -log(1-D_expert)` as proxy reward. Construct raw GAE and
   critic targets from this reward, then standardize only actor advantages.
4. Run PPO epochs with fixed old log probabilities, proxy rewards and value
   targets. Actor/value updates do not propagate through the discriminator.
   Recollect before fitting another discriminator version.

The original GAIL policy solver is TRPO; this declared teaching variant uses
the full PPO-Clip solver. Uniform transition weighting is an empirical
occupancy-matching approximation, not an exact discounted-occupancy estimator.
The discriminator is
[`discriminator.py`](../../dl_utils/imitation_learning/discriminator.py);
stable expert-positive labels and reward signs are kept together.

True environment rewards are recorded for diagnosis and independent evaluation,
never used in the actor, value, or discriminator losses. A regression replaces
all true rewards and checks that every optimized parameter remains identical.
Discriminator loss/accuracy or proxy reward improvement alone does not prove
successful physical imitation.

The default two seeds each collect 20 rollouts of 128 real transitions and two
more after restoration: 2,816 additional real transitions, 88 discriminator
updates, and 176 PPO actor/value minibatch updates. BC incurs no learner
environment interactions. Expert collection and evaluation costs are separate.

## Saving, endings and executed evidence

Checkpoints preserve actor, value/discriminator where applicable, optimizers,
RNG and counters. GAIL records a collector cutoff before an update-boundary
reset, preserves the true successor, and bootstraps through that cutoff.
Fresh-object restoration is followed by real updates; it does not claim an
exact arbitrary-step continuation of an unsaved physical environment.

`load_policy(path)` in the shared policy module constructs a deployment actor
using `training_state.extra.policy_config` and `models.actor`; statistics,
bounds and architecture are self-contained. The final independent evaluation
uses this loader. Full GAIL resumption also restores value and discriminator.

Every invocation creates a unique directory under
`output/reinforcement_learning/imitation_learning/{bc,gail}/`, with config,
versions, source snapshots, raw losses/rollouts, per-run finals, plots and
`protocol.json`. GAIL saves old values/log probabilities, discriminator logits,
proxy rewards, raw advantages and fixed targets for reconstruction. Quantile
ranges describe independent full training runs; evaluation episodes first
aggregate within a trained seed.

The defaults were executed for seeds 7 and 19, including checkpoint reload,
actual resumed updates and independent evaluation. Expert BC final means are
58.05/57.95. PPO-GAIL means are 17.46/-19.44 after 2,816 real transitions.
One GAIL seed improves substantially and the other remains weak; both are kept.
This short comparison supports BC learning on this task, not a general ranking
or a claim of GAIL convergence. Longer or paper-scale training was not run.

Local tests additionally cover balanced labels, reward stability, fixed dataset
integrity, trajectory/normalization boundaries, detached rewards/targets,
checkpoint state and independent physical evaluation:

```bash
uv run --locked --no-sync python -m pytest -q tests/test_imitation_offline_rl.py
```

See the [implementation plan](../IMPLEMENTATION_PLAN.md) for the selected branch
coverage and [offline comparison](../4.0_offline_rl/README.md) for imitation of
mixed-quality logs without new environment data.
