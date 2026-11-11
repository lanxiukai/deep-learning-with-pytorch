# DreamerV3: selected low-dimensional discrete implementation

This lesson implements the complete selected learning loop from the
[Nature paper, published 2 April 2025](https://www.nature.com/articles/s41586-025-08744-2),
using official commit
[`e01491fad6434b2245a3b8ca201dd7faedcc458c`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c)
for implementation details. It is an independent PyTorch teaching implementation
with a small CPU profile, not a paper-scale benchmark reproduction. No reference
repository, JAX package, downloaded dataset, or GPU is needed at runtime.

The companion theory is `7.4e-latent-world-models-and-dreamerv3.md`, with policy
gradient foundations in `7.3b-policy-gradient.md`, multistep targets in
`7.2e-multistep.md`, and measurement conventions in
`7.5-rl-data-and-evaluation.md`. These are reading references; they are not
runtime dependencies or files modified by this implementation.

Run from the repository root:

```bash
uv run --locked --no-sync python reinforcement_learning/5.0_model_based_rl/3.0_dreamerv3.py
```

Configure constants in the [entry](3.0_dreamerv3.py). Its `main()` displays real
collection, whole-episode observation inference, model losses, imagination,
actor/value labels, replay value loss, one joint optimizer update, slow critic
update, checkpoint recovery, and independent real-policy evaluation. Shared
modules contain networks, distributions, replay, individual losses, optimizer,
and checkpoint primitives; they contain no experiment runner.

## Fixed version choices

The exact reference files are
[agent.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py),
[rssm.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/rssm.py),
[configs.yaml](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/configs.yaml),
[heads.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/heads.py),
[outs.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/outs.py),
[opt.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/opt.py),
[nets.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/nets.py),
and [utils.py](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/embodied/jax/utils.py).
The [archived Nature full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12003158/)
provides the same paper when the publisher redirects through its cookie service.

| Choice | Selected implementation |
|---|---|
| Continuation and discount | `contdisc=True`: the real continuation target is `(1 - terminal) * (1 - 1/333)`; imagined returns and weights apply discount 1, avoiding a second gamma |
| Imagined starts and weights | All valid posterior positions, including terminal positions, as in the fixed code; weights are cumulative model-predicted continuation including the starting state's prediction |
| Return targets | Current critic, `slowtar=False`, lambda 0.95; slow critic is a regularizer, not the label generator |
| Replay critic | Weight 0.3; labels combine real arrival rewards with imagined starting returns; `repval_grad=True` allows gradients into observation representations |
| Reward gradients | `reward_grad=True`; real reward prediction shapes the world-model representation |
| KL | Sum independent categorical factors; stop posterior for dynamics, stop prior for representation; free-nat floor 1; loss scales 1 and 0.1 |
| Distributions | RSSM unimix 0.01 and straight-through samples; actor unimix 0.01, REINFORCE only |
| Output scale | 255 original-axis bins spanning `symexp(-20)` to `symexp(20)`; reward/value output matrices and biases start at zero; paired mean avoids initial cancellation error |
| Normalization | RMSNorm epsilon `1e-4`; return 5th/95th percentile EMA rate 0.01, no debias, scale floor 1; value/advantage normalization are identity |
| Slow critic | Exact initial copy, frozen parameters, EMA rate 0.02 after each completed joint update; regularizer weight 1 |
| Optimizer | Tensor-norm AGC 0.3, parameter-norm floor `1e-3`; LaProp beta1 0.9, beta2 0.999, epsilon `1e-20`, no weight decay/Nesterov; learning rate `4e-5`, warmup 1000 joint updates |

Two source differences are intentional and explicit:

- The Nature optimizer paragraph reports beta2 0.99; the fixed code and its
  configuration use 0.999. This implementation chooses the fixed code's value.
- The fixed configuration gives the policy `unimix=0.01`, but `Head.categorical`
  constructs `Categorical(logits)` without forwarding it. This implementation
  applies the 1% actor mixture required by the Nature distribution description
  and companion theory. It therefore does not claim bit-for-bit official-code
  equivalence. Both sampling and actor log probabilities use the same mixture.

The fixed `lambda_return` helper's nominal `val` argument does not participate
in its computation. Its `boot` argument supplies both the one-step boundary
annotation and final recursion boundary. The replay auxiliary loss follows
that computation using imagined starting returns; it does not silently replace
them with old behavior MC returns or slow critic predictions.

## CPU capacity and replay choices

| Component | Fixed default configuration | CPU profile |
|---|---:|---:|
| Deterministic memory | 8192 | 128 |
| RSSM hidden width | 1024 | 32 |
| Independent stochastic variables | 32 | 8 |
| Classes per stochastic variable | 64 | 4 |
| Encoder/decoder/actor/critic MLP width | 1024 | 32 |
| GRU blocks | 8 | 8 |
| Encoder/decoder/actor/critic hidden layers | 3 each | 3 each |
| Reward/continuation hidden layers | 1 each | 1 each |
| Prior/posterior/grouped dynamics hidden layers | 2 / 1 / 1 | 2 / 1 / 1 |
| Reward and value bins | 255 | 255 |
| Imagination horizon | 15 transitions | 15 transitions |
| Sequence sampling | 16 sequences of length 64, with latent context | 8 whole episodes, each 6 observations by default |

The profile has 90,917 trainable parameters. Float32 on one CPU thread replaces
the distributed bfloat16 execution path. The widths, stochastic capacity, batch
size, replay capacity, environment, and budgets are reduced; the selected
prediction, policy, value, regularization, and optimization mechanisms remain.
Image convolutions and continuous action distributions are outside this
explicitly selected vector/discrete scope.

Replay contains complete episodes, including their initial observation and
true final successor. Every sampled episode is inferred from its actual reset
using current model weights. This replaces the official cached-latent refresh
scheme and removes stale midsequence initial states for this short task. A
fresh online episode queue supplies nonoverlapping new episodes first; remaining
batch slots sample uniformly from replay, with replacement. Variable lengths
are padded and masked; no loss, imagined start, or replay return crosses a reset.

## Task and independent evaluation

[`CueMemory`](../../dl_utils/model_based_rl/dreamer_env.py) has a hidden uniform
binary cue. The reset observation shows its sign. Four subsequent steps delay
the final decision; intermediate actions have no environmental effect. The
decision observation supplies timing and an independent distractor, but no cue.
The final action earns +1 if it matches the cue and -1 otherwise, then truly
terminates. The default episode has five real transitions. This requires
history rather than a single-observation action lookup.

An optional earlier external cutoff returns the real successor, reward 0 and
`truncated=True`, with `terminated=False`. The continuation target retains its
discounted continuation. The replay lambda chain ends at that boundary while
retaining its corresponding bootstrap. The default training task has true
terminating episodes; cutoff behavior is tested separately.

Default runs use seeds 0 and 1, each with 3000 real training transitions, a
200-step random prefill, and two joint updates per subsequent collected episode.
There are 1122 optimizer updates per seed, including the unchanged official
1000-update learning-rate warmup. Collection retains the recurrent inference
path during prefill and replaces only the final action with a uniform action.

Frozen evaluation uses separate environment seeds and categorical RNG streams.
It executes encoder + RSSM + actor on real observations, without updating model,
normalization, replay, or optimizer. Scores include 100 fresh episodes per seed
at each fixed checkpoint and a final held-out set after checkpoint loading.
Baselines are uniform random actions and a fixed-action memory-blind policy;
the latter is a chance-level reference, not a trained capacity-matched agent.
A deployment ablation resets recurrent state on every observation. These
references do not constitute a matched no-model Dreamer ablation.

## Requirements, code and exact tests

Tests are in the repository's local `tests/test_dreamerv3.py`. Their small
fixtures exercise contracts; the numbered entry supplies real-environment
training evidence.

| Requirement | Code | Test or executed check |
|---|---|---|
| Multi-step POMDP and hidden cue | `dreamer_env.CueMemory` | `test_memory_task_requires_history_and_oracle_succeeds` |
| Arrival reward and predecessor action indexing | `dreamer_replay.EpisodeReplay`, entry collector | `test_arrival_reward_lambda_and_terminal_vs_cutoff`, replay padding test |
| Categorical RSSM and grouped gated GRU | `dreamer_model.RSSM.core` | `test_grouped_gated_gru_formula_and_architecture` |
| Observation inference versus prior imagination | `RSSM.observe_step`, `RSSM.imagine_step` | Reset test, detached imagination gradient test; real deployment entry |
| True sequence reset | `RSSM.observe_step` | `test_observation_reset_removes_previous_episode_state_and_action` |
| Straight-through categorical and uniform support | `dreamer_distributions.categorical_sample`, `categorical_probabilities` | `test_straight_through_categorical_and_unimix` |
| KL two-side gradient balance and factor sum | `dreamer_losses.world_model_losses` | `test_kl_balancing_gradient_sides_and_factor_sum` |
| Free 1-nat gradient floor | `world_model_losses` | `test_free_nats_floor_has_zero_gradient_below_one_nat` |
| Observation symlog input/reconstruction | `Dreamer.encoder`, `world_model_losses` | Numeric inverse test and world-model gradient test |
| Original-axis two-hot interpolation and mean | `dreamer_distributions.twohot_target`, `twohot_mean` | `test_symlog_inverse_and_original_axis_twohot` |
| Zero reward/value initialization and clipped support | `Dreamer`, two-hot helpers | `test_twohot_zero_initialization_clipping_and_stopped_labels` |
| Separate true terminal and external cutoff | `CueMemory`, continuation target, replay return mask | Continuation soft-label and arrival lambda tests |
| Continue label absorbs gamma exactly once | `world_model_losses`, `imagination_losses` | `test_contdisc_soft_label_distinguishes_real_terminal_and_truncation` |
| No replay crossing or stale midsequence zeros | `EpisodeReplay.sample`, `Dreamer.observe` | `test_replay_true_reset_full_history_padding_and_cutoff_identity` |
| Detached imagination and REINFORCE-only actor | `Dreamer.imagine`, `imagination_losses` | `test_imagined_gradients_have_no_pathwise_world_model_or_state_path` |
| Current-critic lambda labels | `imagination_losses` | `test_imagined_lambda_labels_use_current_not_slow_critic` |
| Slow-critic regularization and update | `imagination_losses`, `replay_value_loss`, `Dreamer.update_slow` | Gradient isolation and joint snapshot/EMA tests |
| Return percentile normalization | `dreamer_distributions.ReturnScale` | `test_return_scale_percentiles_ema_floor_and_state` |
| Real replay critic with scale 0.3 | `replay_value_loss`, entry joint loss | Replay gradient test; displayed coefficient in `main()` |
| Replay critic representation gradients | `replay_value_loss` | `test_replay_critic_gradients_reach_representation_but_not_bootstrap_or_actor` |
| All losses use one parameter snapshot | Entry update loop | `test_joint_forward_snapshot_and_slow_critic_ema` |
| Tensor L2 adaptive clipping and LaProp | `dreamer_optim.LaProp` | Exact two-update numerical test, warmup and nonfinite rejection test |
| Full model/optimizer/EMA/RNG/replay recovery | `dreamer_checkpoint` | `test_full_checkpoint_replays_next_update_and_all_rng_streams` |
| Actual continuation after recovery | Entry automatic boundary restore at step 1500 | Default run records positive `resumed_optimizer_updates` |
| Deployed inference uses memory and actor | `Dreamer.action`, entry `evaluate` | Final original/loaded action traces are checked equal; memory-reset ablation |
| Import has no training/file/RNG/thread effects | Numbered entry module | `test_import_entry_preserves_rng_threads_and_creates_no_run_directory` |
| Independent policy evidence and cost accounting | Entry evaluation/counters | `results.json`, per-seed evaluations and update logs |

Run the focused checks after installing the existing optional test extra if
needed:

```bash
uv sync --locked --extra test
uv run --locked --no-sync python -m pytest -q tests/test_dreamerv3.py
```

## Artifacts and recovery boundary

Each invocation creates a new directory under
`output/reinforcement_learning/dreamerv3/`; previous runs are retained.

| Artifact | Contents |
|---|---|
| `config.json`, `runtime.json`, `source/` | Exact selected configuration, software runtime and portable source copies |
| `seed-N/boundary_training.pth` | Full state at the automatic intermediate recovery boundary |
| `seed-N/training.pth` | Final full state: all networks including slow critic, return EMA, LaProp moments/schedule counter, replay/online queue, named RNG states, training counters and history |
| `seed-N/updates.json`, `losses.png` | Every joint update's losses, normalization/gradient diagnostics and learning curves |
| `seed-N/evaluations.json` | All fixed-budget real-policy evaluations, including individual returns, success flags, lengths and actions |
| `seed-N/random_baseline.json`, `memory_blind_baseline.json` | Independent real-task baseline trajectories |
| `seed-N/loaded_evaluation.json` | Independent environment execution after loading the final checkpoint |
| `seed-N/reset_memory_ablation.json` | Same task with inference state reset at every observation |
| `heldout_success.png`, `results.json` | Per-seed fixed-budget outcomes and real/model/optimization/time costs |

`RESUME_FROM` maps seeds to checkpoint paths. Recovery is defined between
complete episodes and completed joint updates. No environment state is saved,
so arbitrary mid-episode step-equivalent continuation is not claimed. The
default entry actually restores fresh objects at step 1500 and continues to
the same 3000-step budget. Exact next-update recovery is additionally checked
with matching replay draws, categorical streams, optimizer states and parameters.

Training environment steps, replayed positions, imagined transitions, optimizer
updates, evaluation environment steps and wall time are recorded separately.
Imagined predicted rewards are diagnostics, never substituted for real policy
scores. Two short training seeds establish execution and limited task evidence;
they do not establish broad reliability, benchmark performance or paper-scale
reproduction. Fixed learning-rate warmup is preserved even in a short CPU run.

## Executed CPU validation

The default two-seed run is retained at
`output/reinforcement_learning/dreamerv3/20261111T110236.304421Z/`.
It completed in 106.49 seconds, with 3000 training transitions, 1122 joint
updates, 807,840 imagined transitions, and 4500 evaluation transitions per seed.
Each seed restored new model/optimizer/replay objects at step 1500 and executed
600 further optimizer updates. Final checkpoint action traces matched the
pre-load policy exactly on the same fresh environment seeds.

| Real-task success rate | Seed 0 | Seed 1 |
|---|---:|---:|
| Untrained initial evaluation | 0.54 | 0.41 |
| Fixed checkpoint evaluation at step 3000 | 0.52 | 0.53 |
| Loaded policy, separate final held-out set | 0.61 | 0.55 |
| Same final held-out set, reset memory each observation | 0.61 | 0.56 |
| Random baseline, independent baseline set | 0.48 | 0.54 |
| Fixed-action memory-blind baseline, baseline set | 0.43 | 0.47 |

Different evaluation sets have different finite-sample variation. The final
held-out scores do not establish learned memory: resetting memory gives the
same or slightly higher scores. This run demonstrates the complete algorithm,
real deployment, and boundary recovery, with no reliable memory advantage yet.
Longer training and paper-scale experiments have not been performed.

The 25 focused tests passed. The artifact audit reconciles all real replay
transitions, verifies complete episode boundaries, checks all update/model
values are finite, and finds no reward/value-support overflow. Its source
check records a typing-only optimizer overload clarification added after run
launch; the executable optimizer AST is unchanged and the original snapshot
is retained. See `audit.json` and `results.json` in the run directory.
