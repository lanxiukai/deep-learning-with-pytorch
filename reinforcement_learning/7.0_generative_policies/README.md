# Generative policies

These CPU lessons implement conditional action-block Diffusion Policy and
single-action Flow Q-Learning (FQL). Gaussian BC and full flow BC are trained
baselines. Numbered entries own the losses, gradient boundaries, update loops,
checkpoint boundaries and comparisons. Shared components stay flat in
[`dl_utils/generative_policies`](../../dl_utils/generative_policies/).

## Run order

Run from the repository root in the existing locked environment:

```bash
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/0.0_prepare_demonstrations.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/1.0_diffusion_policy.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/3.0_evaluate_diffusion_policy.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/0.0_prepare_dataset.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/2.0_fql.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/4.0_evaluate_fql.py
```

The two branches are independent. All configuration is at the top of each
entry; importing an entry performs no training or writes. Independent evaluation
defaults to every checkpoint in the latest complete training run, or an explicit
`CHECKPOINT_RUN`. No numbered entry imports another numbered entry.

## Data and tasks

Diffusion Policy uses 160 complete upper/lower waypoint demonstrations in
`DetourReaching`: observations contain position and goal, actions are two
bounded velocity commands, and both routes around a circular obstacle are
valid. Expert mode is hidden from policy observations. Segment collision and
goal arrival truly terminate; the 40-step external cutoff truncates. The
collection produced 3,202 actual transitions with 100% expert success.
Data live in `data/reinforcement_learning/detour_demonstrations_v1/`.

FQL shares `data/reinforcement_learning/mixed_control_v1/` with the offline RL
lessons. Its 120 complete `ContinuousControl` trajectories contain bounded
analytic expert, noisy expert and uniform random behaviors: 6,639 real
transitions. State is two positions and two velocities; physical action bounds
are `[-1,-0.5]..[1.5,1]`. Failure truly terminates; the continuing task's 60-step
external sampling cutoff truncates. True final successors are retained.
Mean collection returns were 58.20 / 56.07 / -24.80 for these behavior classes.

Both immutable datasets use whole-trajectory 70/15/15 train/validation/test
splits. Observation means and standard deviations fit only training trajectories.
Actions use the declared legal bounds to map to `[-1,1]`; action normalization
does not fit held-out extrema. Preparation retains existing versioned data
instead of overwriting it. Optimizers sample training indices only; evaluation
trajectories never enter the fixed logs. Collection metadata records sources,
seeds, behavior quality, complete end flags, splits, units and collection cost.

## Diffusion Policy conventions

The default observation/prediction/execution horizons are 2 / 8 / 3.
Observations precede actions. A training prediction starts at `t-To+1`; its
first `To-1` action positions refer to the past. Deployment executes only
`prediction[To-1:To-1+Ta]`, then reads new observations and regenerates.
Cold start repeats the first observation; training pads first/last actions
within the same trajectory. Windows never cross resets and never condition
on future observations.

The denoiser is a temporal one-dimensional U-Net with downsampling,
upsampling, skips and observation/time FiLM in every residual block. The
observation encoder runs once per generated block and is reused across all
24 DDPM reverse levels. Training samples noise and a noise level, applies
the complete cosine forward process, and averages epsilon-prediction MSE
over every action/time coordinate. Reverse generation uses the exact DDPM
posterior with fixed posterior variance and declared `x0` clipping; the final
reverse level adds no noise. All levels run; no DDPM levels are skipped.
Deployment uses current weights, one sampled block and fresh noise, with no EMA,
candidate-block averaging, reward model or Q guidance.

Gaussian BC receives identical history and predicts the identical full action
block. It fits a fixed diagonal Gaussian likelihood (standard deviation 0.2)
and deploys its bounded mean. The default Gaussian MLP has 27,736 parameters;
the U-Net has 27,826, a 0.32% difference. Both get 400 optimizer updates,
batch size 64 and training seeds 11/29/47. Execution lengths 1, 3 and 7 are
explicit inference ablations at the same prediction horizon and checkpoint.

## FQL conventions

The full flow BC teacher learns a conditional velocity from straight
noise-to-data interpolation. Its complete 10-step Euler integration from the
provided Gaussian latent, clipped at the endpoint, is the teacher policy.
The teacher is independently parameterized and receives only flow-matching
gradients. The one-step student's raw output stays unbounded for distillation;
Q inputs and executed actions are clipped to `[-1,1]`.

Each FQL update computes all losses from one parameter snapshot:

1. Current student plus fresh noise supplies the next action. Frozen target
   twin Q constructs `r + gamma*(1-terminated)*mean(target_Q)`; external
   truncation preserves bootstrap. The current twin Q fits dataset actions.
2. Flow matching trains the teacher on dataset behavior, independently of Q.
3. Full detached teacher integration and the student use the same latent.
   Student loss is `-mean(current_twin_Q) + 10*mean_squared_distillation`.
   Critic weights are fixed on this branch while `dQ/da` remains available.
4. One joint Adam update is followed by target-Q EMA with tau 0.005 per update.

Default target aggregation and actor aggregation are both **mean**, matching
the fixed FQL reference. An explicitly configured target minimum is supported;
actor Q still uses the mean. There is no target actor, teacher next-action
target, entropy term, SAC temperature or Q-loss normalization. Squared losses
average action dimensions. Teaching networks use two 64-wide hidden layers;
they do not reproduce the official benchmark architecture.

All methods train for 600 updates, batch size 64, on the same fixed data and
seeds 11/29/47. Comparisons include Gaussian BC, complete flow BC, FQL,
`fql_no_q` (only the student's Q coefficient is zero), and
`fql_independent_noise` (teacher/student latent correspondence is broken).
Independent evaluation also reports a named zero-latent inference ablation.
FQL deployment calls only the student once per real action; flow BC makes all
10 teacher calls. Critic and teacher are absent from FQL action selection.

## Records, resume and evidence

Every training/evaluation invocation creates a unique directory under
`output/reinforcement_learning/`, retaining prior runs. Records include recipe,
runtime, source snapshots, raw losses and per-seed scores, episode trajectories,
normalization, actual real interactions, generation calls and wall time.
Plots describe independent training seeds; episode averages are formed first.
Quantiles across three seeds are descriptive, not confidence intervals.
The final fixed update budget selects the checkpoint; evaluation never selects
hyperparameters or feeds optimization.

`training.pth` contains every current/target model, Adam state, update counter,
batch RNG, generation RNG, global Torch RNG, loss history, dataset metadata and
recipe. `RESUME_FROM={(method, seed): checkpoint_path}` resumes an offline
optimizer-update boundary; increase `UPDATES` to the desired total. Recipe and
dataset identity must agree. Since optimization reads fixed logs and makes no
environment steps, no live environment state is required for this boundary.
The tests actually continue Gaussian BC, diffusion, flow BC and FQL updates
and compare all resumed weights exactly with uninterrupted runs.

The representative training run observed Diffusion Policy return -2.459 to
2.228 and 70% success, versus parameter-matched Gaussian BC -1.140 to 0.382
and 33.3% success at execution length 3. FQL's mean return improved -11.671
to 17.830, while Gaussian BC reached 52.172 and full flow BC 30.917.
The independent-noise ablation reached 39.107 and no-Q student 2.346 in this
short run. These finite-budget results do not establish that the FQL mechanism
outperforms its baselines or that breaking latent correspondence is generally
beneficial. Independent evaluation uses separate seeds and is recorded by
the evaluation entries. Longer training and paper-scale robotics/OGBench
experiments have not been run.

Run the [mechanism/recovery tests](../../tests/test_generative_policies.py):

```bash
uv run --locked --no-sync pytest -q tests/test_generative_policies.py
```

See the [implementation mapping](IMPLEMENTATION_MAPPING.md) for the fixed
first-party references and each formal responsibility. Companion theory is
read-only reading-guide 7.4f, with 7.1a for scope and 7.5 for evaluation;
the code has no sibling-repository runtime dependency.
