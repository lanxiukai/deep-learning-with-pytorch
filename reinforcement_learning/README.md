# Reinforcement learning

The [classical lessons](1.0_classical_rl/README.md) implement eight groups in
21 runnable CPU entries. Small controlled tasks expose how actions, observations,
targets, parameter updates, and planning queries differ. NumPy and Matplotlib
come from the repository's existing [locked environment](../README.md#quick-start);
no dataset, download, GPU, or additional runtime dependency is needed.

## Runnable entries

Configure a script's top-level constants, then run it from the repository root:

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/1.0_bandit_comparison.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/2.1_dynamic_programming.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/7.1_mcts.py
```

Use the same command with any linked entry below. Each script owns its explicit
algorithm/run/interaction loops and guarded `main()`; importing one does not
start an experiment. Entries do not import numbered scripts from each other.

| Group | Entry | Implemented comparison and task |
|---|---|---|
| 1: exploration | [1.0 stationary bandit](1.0_classical_rl/1.0_bandit_comparison.py) | Epsilon-greedy, UCB1, Beta–Bernoulli Thompson sampling, gradient bandit |
| 1 | [1.1 nonstationary bandit](1.0_classical_rl/1.1_nonstationary_bandit.py) | Sample averages versus constant-step estimates on controlled switching and drifting means |
| 1 | [1.2 contextual bandit](1.0_classical_rl/1.2_contextual_bandit.py) | Context-aware versus context-ignoring estimates and a contextual oracle |
| 2: known models | [2.0 policy evaluation](1.0_classical_rl/2.0_policy_evaluation.py) | Linear solve versus synchronous policy evaluation on one grid |
| 2 | [2.1 dynamic programming](1.0_classical_rl/2.1_dynamic_programming.py) | VI, PI, truncated PI, cyclic asynchronous VI; analytic shortest-path reference |
| 3: Monte Carlo | [3.0 MC prediction](1.0_classical_rl/3.0_mc_prediction.py) | First-visit and every-visit prediction on Random Walk |
| 3 | [3.1 MC control](1.0_classical_rl/3.1_mc_control.py) | Epsilon-soft control and fresh-sample frozen greedy evaluation |
| 3 | [3.2 off-policy MC](1.0_classical_rl/3.2_off_policy_mc.py) | Ordinary/weighted prediction, weighted MC control, recorded behavior probabilities |
| 4: one-step TD | [4.0 TD prediction](1.0_classical_rl/4.0_td_prediction.py) | TD(0) with an exact policy-value reference |
| 4 | [4.1 tabular control](1.0_classical_rl/4.1_tabular_control.py) | Sarsa, Expected Sarsa, Q-learning, Double Q-learning on Cliff Walking |
| 4 | [4.2 maximization bias](1.0_classical_rl/4.2_maximization_bias.py) | Q-learning versus Double Q-learning on a noisy two-stage task |
| 5: longer credit | [5.0 n-step TD](1.0_classical_rl/5.0_n_step_td.py) | One/multistep prediction and short terminal/cutoff tails |
| 5 | [5.1 n-step Sarsa](1.0_classical_rl/5.1_n_step_sarsa.py) | One/multistep control and fresh frozen-policy evaluation |
| 5 | [5.2 TD(lambda)](1.0_classical_rl/5.2_td_lambda.py) | TD(0), accumulating/replacing traces, frozen-value forward/backward check |
| 6: learned models | [6.0 Dyna-Q](1.0_classical_rl/6.0_dyna_q.py) | Q-learning with 0/5/20 learned-model backups per real action |
| 6 | [6.1 Dyna-Q+](1.0_classical_rl/6.1_dyna_q_plus.py) | Real-time exploration bonuses in blocking and shortcut mazes |
| 6 | [6.2 prioritized sweeping](1.0_classical_rl/6.2_prioritized_sweeping.py) | Residual/predecessor scheduling versus uniform Dyna backups |
| 7: decision-time search | [7.0 rollout](1.0_classical_rl/7.0_rollout.py) | Uniform continuation rollouts at explicit model-call budgets |
| 7 | [7.1 MCTS](1.0_classical_rl/7.1_mcts.py) | UCT, matched-budget rollout, and no-search evaluation on delayed rewards |
| 8: linear prediction | [8.0 linear TD projection](1.0_classical_rl/8.0_linear_td_projection.py) | On-policy TD, projected Bellman fixed point, least-squares value projection |
| 8 | [8.1 Baird counterexample](1.0_classical_rl/8.1_baird_counterexample.py) | Deterministic expected and sampled importance-weighted TD divergence |

## Classical lesson numbering

All Python files under `reinforcement_learning/` are runnable entries named
`A.B_name.py`; `A` and `B` are nonnegative integers and every `A.B` prefix is
unique within its directory. In `1.0_classical_rl/`, `A` identifies the group
in the table and `B` its entry order. Each family starts at `A.0`.
Ordinary importable modules live in
[`dl_utils/classical_rl/`](../dl_utils/classical_rl/).

## Results and interpretation

Every invocation creates a new output directory under
`output/reinforcement_learning/`, preserving prior results. Configuration,
runtime versions, exact random-stream recipes, raw observations or
reconstructible trajectories, per-run finals, source snapshots, and figures
make the results inspectable. The [protocol guide](1.0_classical_rl/README.md)
describes the stationary bandit's existing format and the other entries'
shared reporting format.

Quantile bands describe independent complete learning or search/evaluation
runs; individual correlated time steps are not independent replications.
DP/reference calculations are deterministic. Search does not train a global
policy, and Baird's increasing error is an intentional instability result.
These controlled tasks establish mechanisms, not general algorithm rankings.

Companion theory remains the read-only `reading-guide` series: 7.1 for
dependencies, 7.1a for implementation choices, 7.2b–7.2g for the classical
mechanisms, and 7.5 for data and evaluation. These text labels introduce no
sibling-repository runtime dependency. Return to the
[repository guide](../README.md#repository-guide) for the other lesson families.
