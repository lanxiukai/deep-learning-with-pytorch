# Classical reinforcement learning

Eight groups and 21 runnable entries cover exploration, exact models, sampled
prediction/control, multistep credit, learned-model planning, decision-time
search, and linear prediction. The [entry table](../README.md#runnable-entries)
links every script and defines the numbering convention.

Run entries from the repository root in the existing locked CPU environment:

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/1.0_bandit_comparison.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.1_tabular_control.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/8.1_baird_counterexample.py
```

No dataset, download, GPU, or extra runtime dependency is required. Each entry
defines its constants, constructs learners/tasks, shows the algorithm and
interaction loops, aggregates results, and saves artifacts in guarded `main()`.
Importing modules does not run experiments or seed global RNGs. Ordinary
importable helpers live in [`dl_utils/classical_rl/`](../../dl_utils/classical_rl/);
numbered lesson scripts are never used as importable shared modules.

## Suggested reading path

The numbered groups organize code by theme, rather than imposing one strict
execution order. Follow the theory's first-pass route while keeping these
existing filenames and experiments:

1. Start with `1.x` exploration and `2.x` known-model evaluation/planning.
2. Read [3.0 MC prediction](3.0_mc_prediction.py) and
   [3.1 MC control](3.1_mc_control.py), then `4.0`–`4.2` TD prediction and
   tabular control. Introduce behavior/target policies and the basic on-policy
   versus off-policy distinction before TD/control; return to
   [3.2 full-trajectory MC importance sampling](3.2_off_policy_mc.py) afterward.
   This follows theory 7.2d sections 1–4 before its section 5.
3. Continue through [5.0 n-step TD](5.0_n_step_td.py),
   [5.1 n-step Sarsa](5.1_n_step_sarsa.py), and
   [5.2 lambda returns/traces](5.2_td_lambda.py). Theory 7.2e sections 1–4
   establish the on-policy multistep/trace chain before its section 5 returns
   to multistep importance sampling. These `5.x` entries are on-policy;
   `3.2` is full-trajectory MC correction, not an off-policy n-step TD/Sarsa
   experiment. A reusable ratio helper alone does not supply that experiment.
4. Use [8.0 linear TD/projection](8.0_linear_td_projection.py) and
   [8.1 Baird](8.1_baird_counterexample.py) as the common base before the
   [deep branches](../2.0_deep_rl/README.md). First read theory 7.2g section 1
   (parameter sharing/semigradients), section 2.1 (the projected Bellman
   equation), then section 3 (the counterexample). Return to section 2.2's
   on-policy stability proof and section 2.3's independent-successor sampling
   argument when those proof/gradient questions arise.

The `6.x` Dyna/model branch can proceed in parallel after tabular control.
The `7.x` rollout/MCTS branch is a separate search choice, not a prerequisite
for linear TD, DQN or policy gradients. Delaying a proof or reading return
does not change an update rule or add an algorithm to the implemented scope.

## Tasks and experiment protocols

### 1. Bandits and exploration

[1.0](1.0_bandit_comparison.py) shares one stationary Bernoulli task across
epsilon-greedy, UCB1, Beta–Bernoulli Thompson sampling, and gradient bandit.
Its fixed probabilities are
`(0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80)`;
each method has 100 independent runs of 5,000 pulls. Defaults are seed 42,
epsilon 0.1, Beta(1, 1) priors, and gradient step size 0.1. These settings are
fixed before the experiment; no hyperparameter search is performed.

| Learner | Selection and update |
|---|---|
| Epsilon-greedy | Explore uniformly among all arms; otherwise sample uniformly among exact maximum-value ties. Update only the chosen sample mean using the incremented count. |
| UCB1 | Visit arms `0..K-1` once; then maximize $Q_t(a)+\sqrt{2\log(t+1)/N_t(a)}$, with $t$ prior pulls and no denominator smoothing. |
| Thompson sampling | Sample candidate Bernoulli means from independent Beta posteriors; update the chosen alpha/beta with reward and `1-reward`. |
| Gradient bandit | Stable softmax over zero-initialized preferences. Update all preferences using the old policy and prior-reward mean baseline; incorporate the current reward into the baseline last. |

Gradient bandit's baseline begins at zero and its update is

$$
H_{t+1}(a)=H_t(a)+\alpha(R_{t+1}-b_t)
\left[\mathbf 1\{A_t=a\}-\pi_t(a)\right].
$$

Only the environment and evaluator know true means. Learners receive arm
counts and observed action/reward pairs. UCB1 assumes stationary `[0,1]`
rewards. Its score differs from the smoothed
$Q+c\sqrt{\log(t+1)/(2(N+1))}$ in the
[Hands-on-RL chapter 2 notebook, commit `4a151a4b`](https://github.com/boyu-ai/Hands-on-RL/blob/4a151a4bfeafd3061c0e0ef59bece25ca8fb2bf8/第2章-多臂老虎机问题.ipynb);
the entry follows companion theory 7.2b section 3.1. Reference code is not
copied or imported.

The three stationary learning metrics after $T$ pulls are

| Metric | Definition |
|---|---|
| Cumulative realized reward | $\sum_{t<T}R_{t+1}$ |
| Cumulative optimal-action proportion | $T^{-1}\sum_{t<T}\mathbf 1\{p_{A_t}=\max_a p_a\}$; every exactly tied best arm counts |
| Cumulative pseudo-regret | $\sum_{t<T}(\max_a p_a-p_{A_t})$; selected true-mean gaps, not sampled oracle reward minus observed reward |

The mean pseudo-regret curve estimates expectation over full learning runs.
Optimal-action proportion is cumulative, not a pointwise action probability.
These metrics include learning-time exploration; they do not evaluate a
separately frozen deployment policy.

[1.1](1.1_nonstationary_bandit.py) compares the same epsilon-greedy selection
with sample-average and constant-step updates. Both fixed schedules are reused
across 30 runs: a switch after 3,000 of 6,000 pulls and smooth sinusoidal drift.
The dynamic oracle uses each pull's current best mean. Constant alpha 0.1
tracks recent rewards; the underlying learner never sees the schedule.

[1.2](1.2_contextual_bandit.py) compares separate per-context estimates with
one context-ignoring table on means `((0.9,0.2),(0.1,0.8))`. Uniform contexts
are matched between methods within a run and independent between runs; each
method has 30 runs of 5,000 pulls. The contextual oracle's mean is 0.85; the
best context-ignoring mean is 0.5. Its pseudo-regret uses the observed context's
oracle, with no future context information supplied to selection.

### 2. Known-model evaluation and dynamic programming

[2.0](2.0_policy_evaluation.py) compares a linear solve and synchronous policy
evaluation on the same 4-by-4 grid, uniform policy and discount 0.9. Terminal
corners have zero continuation value; entering them still pays the final step
reward. Save the complete value history, Bellman residual, exact error and
the residual-derived error bound.

[2.1](2.1_dynamic_programming.py) implements VI, fully evaluated PI, truncated
PI with three evaluation sweeps, and cyclic asynchronous VI on that same grid.
VI reads the previous vector; asynchronous updates immediately write one
state. Truncated PI improves first and then evaluates its fixed new policy;
depth one agrees with VI. PI retains an existing maximizing action at ties.
Asynchronous stopping uses a full current-vector residual, not one state's
small update. Discounted shortest-path values supply an independent analytic
reference; extracted policies are evaluated separately by a linear solve.

These are deterministic calculations with no fictitious independent trials.
Cost records distinguish logical nonterminal state backups from full residual
scans. Outer iteration counts are not interchangeable with model work.

### 3. Monte Carlo prediction and control

[3.0](3.0_mc_prediction.py) compares first-visit and every-visit MC on complete
Random Walk episodes. First visits are determined in forward time even when
returns are accumulated backward. [3.1](3.1_mc_control.py) freezes an
epsilon-soft behavior-policy snapshot during each training episode and updates
action values from complete returns, then evaluates a frozen greedy policy
with fresh RNG streams.

After the `4.x` control comparison, return to
[3.2](3.2_off_policy_mc.py), which retains actual behavior and target probabilities
from a covering uniform behavior. Ordinary IS includes zero-weight episodes
in its count; weighted IS normalizes accumulated weights. Prediction ratios
include the current action. Weighted off-policy Q control starts with the
following-action ratio because the current action is already conditioned upon.
No importance clipping is hidden in these comparisons; coverage and large
weights remain visible. Exact target-policy values and frozen control
evaluation provide different reference questions.

### 4. One-step prediction and control

[4.0](4.0_td_prediction.py) predicts a fixed random-walk policy with TD(0) and
an exact value reference. [4.1](4.1_tabular_control.py) compares Sarsa, Expected
Sarsa, Q-learning and Double Q-learning on the same Cliff Walking task.
Cliff contact costs -100 and resets to start without terminating; reaching the
goal terminates. Sarsa reuses its sampled successor action, Expected Sarsa
averages the actual epsilon-greedy probabilities including ties, Q-learning
maximizes, and Double Q separates selection from the other table's estimate.

[4.2](4.2_maximization_bias.py) isolates maximum-selection bias with ten noisy
successor actions of mean -0.1 against a zero-reward exit. It records choices,
estimates, training rewards and frozen evaluation. Neither one noisy outcome
nor one learned table establishes a general ranking.

### 5. Multistep targets and traces

[5.0](5.0_n_step_td.py) and [5.1](5.1_n_step_sarsa.py) compare `n=(1,4,8)`.
They use on-policy data; the later multistep-IS reading return is separate.
Their online loops flush all short tails at an episode boundary. A true
terminal uses zero continuation; an external cutoff bootstraps from the last
real successor and preserves that state in the log. The reset state is never
spliced into the old trajectory. Recorded lengths/update counts establish
the actual interaction and update budget. Sarsa also evaluates a frozen
greedy policy using fresh streams.

[5.2](5.2_td_lambda.py) compares TD(0), accumulating traces and replacing
traces. It separately verifies the forward/backward identity with frozen
values and an offline total increment. That identity is not asserted for
ordinary online TD(lambda) with changing values. Traces reset at sampling
boundaries, while the cutoff target retains its real successor bootstrap.

### 6. Learned models and planning

[6.0](6.0_dyna_q.py) uses a deterministic maze with 20 independent runs of
3,000 real actions and `n=(0,5,20)` planning updates. A real Q-learning update
precedes uniform backups from the learned model. [6.1](6.1_dyna_q_plus.py)
uses both blocking and shortcut mazes, 5,000 real actions and a change after
2,000. Dyna-Q+'s clock advances only with real actions; its exploration bonus
applies only to planning, including explicit zero-reward self-loop entries
for untried actions at known states.

[6.2](6.2_prioritized_sweeping.py) compares uniform Dyna with residual and
predecessor scheduling. The prioritized variant queues the real transition's
residual and changes values through model backups rather than performing an
extra direct real update. Queue staleness, actual backups and residual/priority
queries are tracked. Planning budgets, real interactions and priority work
remain separate costs. Saved final models/Q tables and exact frozen-greedy
start values complement learning-time goal counts.

### 7. Rollout and MCTS

[7.0](7.0_rollout.py) and [7.1](7.1_mcts.py) use a stochastic delayed-reward
task with horizon four, discount 0.95, 20 independent search/evaluation runs
and 40 episodes per run. Compare no search, fixed-uniform-continuation rollout,
and UCT at explicit model-call budgets of 32, 128 and 2,048 per real decision.
The tree is rebuilt at each decision; there is no global learned policy.
Actual environment calls, simulated model calls and completed simulations are
saved separately. Only complete simulations fit inside the remaining budget.

UCT samples stochastic successors, backs up depth-specific suffix returns and
selects the final root action by visits. Exact backward induction gives
optimal start value 1.02885. Fixed-continuation rollout evaluates a different
continuation: it can consistently prefer the safe 0.65 exit even with many
samples. Low UCT budgets can also miss the delayed payoff. More model calls
do not remove a biased continuation rule or prove general search superiority.

### 8. Linear value prediction and instability

[8.0](8.0_linear_td_projection.py) uses an irreducible, aperiodic three-state
chain with its actual stationary distribution `(6,3,4)/13`, two shared features
and discount 0.9. Across 20 independent 30,000-transition runs, sampled
on-policy TD targets the projected Bellman equation `Aw=b`. The separately
computed least-squares value projection solves a different equation and
minimizes a different error. Both exact references, stationary weighting,
sampled transitions and weight checkpoints are saved; finite-budget sampled
distance from the TD fixed point remains observable.

[8.1](8.1_baird_counterexample.py) uses the unnormalized seven-state/eight-weight
features from companion theory 7.2g section 3, initial weights
`(1,1,1,1,1,1,10,1)`, zero rewards, discount 0.99 and step size 0.01. Compare
the deterministic uniform-state expected update with 20 independent sampled
behavior chains of 5,000 transitions. Solid action probability is `1/7` with
importance weight 7; dashed probability is `6/7` with weight 0. The zero value
is representable. Weight norms, value errors and the expected-update spectrum
expose divergence rather than optimization success; defaults stay finite.

## Endings, random runs and evidence

Prediction MC uses proper complete episodes, without passing a capped fragment
off as a full return. TD/multistep entries record termination versus external
cutoff, retain real successors, and bootstrap only when continuation exists.
Frozen-policy evaluation records its own cutoff flags and reports observed
prefix reward when capped. Evaluation episodes from one learned policy are
first aggregated within that run; they do not count as extra training runs.

NumPy `Generator(PCG64(...))` objects use local `SeedSequence` constructions;
each entry saves its actual recipe and seed descriptors. Independent full
runs receive equal weight. Plots show means and descriptive empirical
10th–90th percentile bands; CSVs include sample SD. These bands are not
confidence intervals, and correlated time steps are not replications.
Single-budget evaluation plots use mean markers with vertical q10–q90 ranges.
Deterministic references use a single line with zero sampling dispersion.

## Preserved outputs

Each invocation creates a unique directory below its entry's `OUTPUT_DIR`
under `output/reinforcement_learning/`, without resetting prior results.
Historical bandit directories and their original source paths remain unchanged.
New source snapshots use portable repository-relative layout for the actual
numbered entry and shared dependencies used by that invocation.

The local `output/reinforcement_learning/classical_rl_results.json` indexes
verified default invocations.

| Records | Format |
|---|---|
| Shared entry configuration and versions | `config.json`, `runtime.json`, `source/<repository-relative-path>` |
| Seeds and raw task records | `seeds.json` plus entry-specific NPZ/JSON files for trajectories, final tables/weights/models, end flags and diagnostics |
| Prepared report `name` | `name_raw.npz`, `name_curves.csv`, `name_finals.csv`, `name_summary.json`, `name.png` |
| Stationary bandit format | `config.json`, `protocol.json`, `seeds.json`, eight-array `trajectories.npz`, `final_states.json`, `final_metrics.csv`, `curves.csv`, `summary.csv`, `summary.png`, `source/` |

For the stationary entry, RNG keys remain
`(run_index, algorithm_id, stream_id)` with root seed 42, algorithm IDs 0–3
in the table's order, and actions/rewards stream IDs 0/1. Full
`SeedSequence.state` is retained. Its final states include counts/values,
Beta parameters or preferences/policy/baseline. `protocol.json` marks completion
after all writes. Raw arrays use zero-based arm indices and CSV pulls start
at one. Loading NumPy artifacts requires no pickled objects.

## Shared code and checks

| Responsibility | Source |
|---|---|
| Bandit tasks and selection/update state | [bandits.py](../../dl_utils/classical_rl/bandits.py) |
| Finite MDPs and exact policy values | [tabular.py](../../dl_utils/classical_rl/tabular.py) |
| Action probabilities and ties | [policies.py](../../dl_utils/classical_rl/policies.py) |
| Finite targets, visitation and importance products | [returns.py](../../dl_utils/classical_rl/returns.py) |
| Local trace primitives | [tabular_updates.py](../../dl_utils/classical_rl/tabular_updates.py) |
| Learned models, predecessors and maze tasks | [planning.py](../../dl_utils/classical_rl/planning.py) |
| Search task, exact oracle and UCT statistics | [search.py](../../dl_utils/classical_rl/search.py) |
| Explicit random streams | [randomness.py](../../dl_utils/classical_rl/randomness.py) |
| Stationary trajectory metrics and exports | [evaluation.py](../../dl_utils/classical_rl/evaluation.py), [artifacts.py](../../dl_utils/classical_rl/artifacts.py) |
| Record-only shared experiment outputs | [reporting.py](../../dl_utils/classical_rl/reporting.py) |

The existing optional `test` extra supplies pytest. Local focused tests and
generated outputs follow the repository's ignore convention:

```bash
uv sync --locked --extra test
uv run --locked --no-sync python -m pytest -q tests/test_multi_armed_bandit.py tests/test_classical_foundations.py tests/test_classical_sampling.py tests/test_classical_planning.py
```

Tests check exact updates, terminal/cutoff semantics, reference equations,
importance ratios, planning/search budgets, independent streams, import
behavior and complete small artifacts. Actual fixed-budget runs establish
the supplied demonstrations separately. Return to
[reinforcement-learning navigation](../README.md) for all 21 commands/entries
and the read-only theory references.
