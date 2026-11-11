# Fixed-log BC, IQL and continuous CQL

These CPU entries train on immutable multi-step logs and evaluate only after
the fixed update budget. All four comparison methods share the same data,
whole-trajectory split, input normalization, actor capacity and discount 0.99.
The formal targets follow `reading-guide` 7.4b and continuous SAC 7.3e.

```bash
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/0.0_prepare_dataset.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/1.0_offline_comparison.py
```

[0.0](0.0_prepare_dataset.py) prepares the shared log used also by FQL.
[1.0](1.0_offline_comparison.py) visibly implements separate BC and IQL branches
and a full SAC base with conservative coefficient zero or one. All collection,
targets, losses, parameter updates and evaluation responsibilities stay explicit;
no third-party `Agent.train()` is called.

## Data and policy units

`data/reinforcement_learning/mixed_control_v1` contains 6,639 transitions from
120 complete expert/noisy-expert/uniform-behavior episodes on the shared
nonlinear control task. There are 84/18/18 training/validation/test trajectories.
[`datasets.py`](../../dl_utils/offline_rl/datasets.py) records actual behavior
quality, seeds, true terminal successors, end flags and fixed source settings.
Its arrays are read-only. Sampling, optimization and normalization use only
training data; validation likelihood is diagnostic and never enters a gradient
or checkpoint selection. No evaluation rollout is appended to the log.

The common
[`NormalizedGaussianPolicy`](../../dl_utils/offline_rl/policies.py) retains
training-only observation statistics in buffers and produces physical bounded
actions. Its joint log density includes tanh and all affine scales. The inverse
for exactly clipped stored actions uses a documented `1e-6` clamp. This teaching
version uses the same state-dependent bounded Gaussian family across methods;
it does not claim the exact network/distribution family or benchmark recipe
of every author's implementation.

## Four separate algorithms

- **BC** minimizes negative log likelihood of logged physical actions. It has
  no learned critic or environment interaction during training.
- **IQL** fits V by optimistic expectile regression against the minimum **old
  target** Q at data actions. It then uses **updated V** with that same old
  target-Q snapshot for clipped exponential advantage-weighted BC. Next, Q
  regresses `r + gamma*(1-terminated)*V(next_obs)`, without actor sampling or
  entropy in the value target. Finally it updates target Q by EMA.
- **Continuous CQL** retains the SAC stochastic actor, twin current/target Q,
  successor entropy, actor path gradient and automatic entropy temperature. A
  fixed, separately named conservative coefficient adds an importance-corrected
  continuous-action log-integral penalty to each critic.
- **Offline SAC** is the identical SAC branch with conservative coefficient
  zero, providing the direct CQL mechanism baseline. It also receives no new
  environment transitions.

The IQL order is **V -> actor -> Q -> EMA**, as in fixed official
[`learner.py` at `09d70024`](https://github.com/ikostrikov/implicit_q_learning/blob/09d700248117881a75cb21f0adb95c6c8a694cb2/learner.py).
Expectile is not a quantile; exponential weights are detached and capped.
Actor updates do not train V/Q through those weights.

CQL draws equal-size strata from uniform actions, `pi(.|s)`, and `pi(.|s')`.
All candidates, including the last group, are evaluated by **Q(s,a)** at the
current state. Every full-support stratum estimates the same complete integral
using its own density. Equal group sizes therefore allow averaging all `3*K`
importance estimates, followed by a stable log and explicit `-log(3*K)` count
correction. This is a stratified estimator, not an approximation that silently
uses one component density for a mixture draw. Physical action-volume factors
are included. The log estimate has finite-sample bias even when its pre-log
importance estimator is unbiased.

Candidates and proposal densities are detached during the conservative critic
step; only Q is optimized. This adapts the candidate sources in the fixed
[official CQL trainer at `d67dbe9c`](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/cql.py)
to explicit asymmetric environment units and the declared normalized integral.
The fixed conservative coefficient is independent of learned SAC alpha.
SAC's environment-unit entropy target translates normalized `-action_dim` by
`sum(log(action_half_range))`; critic/actor/temperature gradients stay separate.

The primitive equations are in
[`losses.py`](../../dl_utils/offline_rl/losses.py); complete update order remains
in the numbered entry. First-update IQL and CQL audit files preserve the values,
candidate sources/densities and current-state Q inputs used by the actual run.

## Recovery, deployment and results

Each default seed makes 600 offline updates, loads a full checkpoint into fresh
objects and performs 20 actual resumed updates. Save actor, critics/targets,
V or temperature as appropriate, all optimizers, RNG and update counters.
Deployment needs only `models.actor` and `training_state.extra.policy_config`;
`load_policy(path)` recreates its architecture and normalization without reading
the dataset. Independent final evaluation uses this loaded tanh-mean action rule.

Run directories under `output/reinforcement_learning/offline_rl/comparison/`
retain source/data provenance, config/versions, raw diagnostics, initial and
post-load evaluation results, all trained seeds, per-run summaries and figures.
Actual optimization/environment/evaluation counters are separate. Every method
has zero training environment steps. CQL additionally records all candidate-Q
evaluations; it uses more computation than the coefficient-zero branch.

Both default seeds (7/19) were executed. Independent final reward prefixes are:

| Method | Seed 7 | Seed 19 |
|---|---:|---:|
| Same-log BC | 6.76 | 12.32 |
| IQL | 3.89 | 4.61 |
| Continuous CQL | -35.29 | -25.07 |
| Coefficient-zero offline SAC | -55.42 | -28.13 |

All runs are retained. This short budget establishes full execution and
recovery, not successful offline improvement over BC: IQL and CQL do not beat
that baseline here. The strong expert-only BC result belongs to a different
dataset. No paper-scale training, large hyperparameter search, or guarantee
of conservative value bounds is claimed. Losses have different definitions
and cannot be compared as control scores.

Tests verify frozen data/splits, expectile/weight gradients, density and sample
count corrections, actual three-source candidate state inputs, update snapshots,
no training environment calls, full restoration and independent evaluation:

```bash
uv run --locked --no-sync python -m pytest -q tests/test_imitation_offline_rl.py
```

See [expert imitation](../3.0_imitation_learning/README.md),
[generative policies](../7.0_generative_policies/README.md), and the
[implementation plan](../IMPLEMENTATION_PLAN.md) for related selected branches.
