# Reinforcement learning

Small controlled tasks expose actions, observations, targets, gradient paths,
world models and policy execution. The existing [21 classical entries](1.0_classical_rl/README.md)
are retained alongside the ten selected remaining groups below. All supplied
short runs use NumPy/PyTorch/Matplotlib in the existing
[locked environment](../README.md#quick-start), without a Gym dependency,
external dataset download or GPU requirement.

## Themes and implementation dependencies

| Theme | Implemented scope and entry guide |
|---|---|
| [1.0 classical RL](1.0_classical_rl/README.md) | Eight groups: exploration, DP, MC/TD, traces, Dyna, rollout/MCTS and linear prediction |
| [2.0 deep RL](2.0_deep_rl/README.md) | DQN/DDQN with independent dueling/PER, REINFORCE/baseline/A2C, GAE/PPO, DDPG/TD3/SAC |
| [3.0 imitation](3.0_imitation_learning/README.md) | Fixed expert preparation, BC, expert-positive PPO-GAIL |
| [4.0 offline RL](4.0_offline_rl/README.md) | Immutable mixed-log preparation and same-log BC/IQL/CQL/coefficient-zero SAC |
| [5.0 model-based RL](5.0_model_based_rl/README.md) | PETS, MBPO and the independently specified DreamerV3 branch |
| [6.0 goal-conditioned RL](6.0_goal_conditioned_rl/README.md) | Full goal-conditioned TD3 versus future-goal HER |
| [7.0 generative policies](7.0_generative_policies/README.md) | Conditional action-block Diffusion Policy, full flow BC and one-step FQL |

## Learning route and return reading

Reading navigation follows the read-only source
`ai-notebooks@2367d4b7a05e7ee127c70ce424f3dcd1db4ca339`:
`7.1-rl-technical-map.md` sections 2–3 define the reading route, while
`7.1a-rl-implementation-plan.md` sections 1–2 keep implementation choices
separate. These logical source references introduce no checkout/runtime
dependency. The 39 existing programs remain grouped by topic; their filename
order is not the first-pass curriculum.

1. Establish MDP/ending/value foundations in theory 7.2a sections 1–4, then
   exploration (`1.x`) and known-model DP (`2.x`).
2. Read/run MC prediction/control (`3.0/3.1`), then TD prediction and control
   (`4.0/4.1/4.2`), then return to full-trajectory off-policy MC (`3.2`).
   This follows 7.2d sections 1–4 before section 5; basic behavior/target-policy
   definitions are introduced before the long-trajectory importance ratios.
3. Continue with on-policy n-step TD/Sarsa (`5.0/5.1`) and lambda returns/traces
   (`5.2`), matching 7.2e sections 1–4. Its section 5 is a later multistep-IS
   reading return: the existing full-trajectory MC IS entry does not implement
   off-policy multistep TD/Sarsa. The
   [classical reading path](1.0_classical_rl/README.md#suggested-reading-path)
   gives the linked entry sequence and coverage boundary.
4. Use linear TD/projection and Baird (`8.0/8.1`) before the deep branches:
   theory 7.2g sections 1 → 2.1 → 3 establish the shared-parameter baseline.
   Return to sections 2.2–2.3 for stability proofs and double-sampling limits
   as the related questions arise. Dyna (`6.x`) can run in parallel after
   tabular control; rollout/MCTS (`7.x`) is an independent selected search
   branch and does not gate function approximation or deep RL.
5. DQN/DDQN (7.3a) and policy learning (7.3b/7.3c) then branch independently.
   Before following the policy branch, read discrete and diagonal-Gaussian
   policy foundations in 7.3b section 1.3; follow
   REINFORCE → learned baseline → one-step AC → GAE/PPO.
   DDPG → TD3 (7.3d) and stochastic maximum-entropy SAC (7.3e) are parallel
   continuous-control routes; SAC does not require TD3. The
   [deep guide](2.0_deep_rl/README.md) states the implemented action spaces and
   gradient conventions.

After the complete SAC base, 7.3e section 6 compares update-to-data ratio (UTD)
and modern stability mechanisms. REDQ, CrossQ and Scaling CrossQ remain
reading comparisons. The Gaussian foundation likewise does not select new
standalone continuous REINFORCE/PPO experiments. Existing continuous PPO-GAIL
and bounded-Gaussian control remain documented in their own implemented branches.
See [coverage boundaries](IMPLEMENTATION_COVERAGE.md#curriculum-coverage-boundaries).

### Implementation prerequisites

These execution dependencies remain distinct from that reading route:

1. PPO/GAE support GAIL, SAC supports CQL/MBPO, and TD3 supports goal-conditioned
   control. BC can start from supervised-learning foundations; PETS needs
   model/planning foundations, with SAC required by MBPO. Ordinary shared
   primitives connect them; numbered scripts never import one another.
2. Prepare the expert set once before either BC or GAIL. Prepare the canonical
   mixed-control log once before IQL/CQL or FQL. Diffusion Policy has its own
   multimodal detour demonstrations and preparation entry.
3. Dreamer trains its own recurrent world model on a memory task. PETS plans
   through a probabilistic ensemble; MBPO branches short model rollouts from
   real replay. These are independent mechanisms, not wrappers around PPO.
4. The generative evaluation entries load saved policies and use independent
   environments. Fixed training budgets select checkpoints, not the highest
   test score.

The [coverage and evidence table](IMPLEMENTATION_COVERAGE.md) separates full
implementation, mechanism checks, actual runs and improvement limitations.
The [execution plan](IMPLEMENTATION_PLAN.md) preserves phase/interface status.

## Runnable entries

### Classical entries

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

### Remaining route entries

Data preparation and policy evaluation are listed explicitly and are not
counted as additional learning algorithms.

| Kind | Entry | Responsibility |
|---|---|---|
| Train/compare | [2.0 / 1.0 DQN](2.0_deep_rl/1.0_dqn.py) | Five independent DQN/DDQN/dueling/PER configurations |
| Train/compare | [2.0 / 2.0 policy gradient](2.0_deep_rl/2.0_policy_gradient.py) | REINFORCE, learned baseline and one-step A2C |
| Train/evaluate | [2.0 / 3.0 PPO](2.0_deep_rl/3.0_ppo.py) | Frozen GAE/value/log-probability snapshots and PPO-Clip |
| Train/compare | [2.0 / 4.0 continuous control](2.0_deep_rl/4.0_continuous_control.py) | DDPG, TD3 and automatic-temperature SAC |
| Prepare data | [3.0 / 0.0 expert trajectories](3.0_imitation_learning/0.0_prepare_expert.py) | One fixed expert log and whole-trajectory splits for both imitation methods |
| Train/evaluate | [3.0 / 1.0 BC](3.0_imitation_learning/1.0_bc.py) | Bounded Gaussian cloning of the fixed expert set |
| Train/evaluate | [3.0 / 2.0 GAIL](3.0_imitation_learning/2.0_gail.py) | Balanced discriminator, fixed proxy rewards and full continuous PPO |
| Prepare data | [4.0 / 0.0 mixed log](4.0_offline_rl/0.0_prepare_dataset.py) | Shared fixed expert/noisy/random transitions for offline RL and FQL |
| Train/compare | [4.0 / 1.0 offline comparison](4.0_offline_rl/1.0_offline_comparison.py) | Same-log BC, IQL, continuous CQL and coefficient-zero SAC |
| Train/plan/evaluate | [5.0 / 1.0 PETS](5.0_model_based_rl/1.0_pets.py) | Probabilistic ensemble, particles and rolling CEM planning |
| Train/evaluate | [5.0 / 2.0 MBPO](5.0_model_based_rl/2.0_mbpo.py) | Real-only dynamics fitting, short model branches and mixed replay SAC |
| Train/evaluate | [5.0 / 3.0 DreamerV3](5.0_model_based_rl/3.0_dreamerv3.py) | Categorical RSSM, imagination and fixed-version Dreamer losses |
| Train/compare | [6.0 / 1.0 TD3 + HER](6.0_goal_conditioned_rl/1.0_td3_her.py) | Original-goal TD3 versus same-episode future-goal relabeling |
| Prepare data | [7.0 / 0.0 detour demonstrations](7.0_generative_policies/0.0_prepare_demonstrations.py) | Two valid routes, trajectory splits and causal windows |
| Train/compare | [7.0 / 1.0 Diffusion Policy](7.0_generative_policies/1.0_diffusion_policy.py) | Conditional temporal U-Net versus capacity-matched Gaussian action blocks |
| Train/compare | [7.0 / 2.0 FQL](7.0_generative_policies/2.0_fql.py) | Full flow teacher, one-step student, twin Q and mechanism ablations |
| Evaluate | [7.0 / 3.0 diffusion evaluation](7.0_generative_policies/3.0_evaluate_diffusion_policy.py) | Independent closed-loop action-block execution and horizon ablations |
| Evaluate | [7.0 / 4.0 FQL evaluation](7.0_generative_policies/4.0_evaluate_fql.py) | Loaded Gaussian/flow/FQL policies on independent true environments |

Example preparation/training/evaluation commands from the root:

```bash
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/0.0_prepare_expert.py
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/1.0_bc.py
uv run --locked --no-sync python reinforcement_learning/3.0_imitation_learning/2.0_gail.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/0.0_prepare_dataset.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/1.0_offline_comparison.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/0.0_prepare_demonstrations.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/1.0_diffusion_policy.py
uv run --locked --no-sync python reinforcement_learning/7.0_generative_policies/3.0_evaluate_diffusion_policy.py
```

## Classical lesson numbering

All Python files under `reinforcement_learning/` are runnable entries named
`A.B_name.py`; `A` and `B` are nonnegative integers and every `A.B` prefix is
unique within its directory. In `1.0_classical_rl/`, `A` identifies the group
in the table and `B` its entry order. Each family starts at `A.0`.
Ordinary importable modules live in
[`dl_utils/classical_rl/`](../dl_utils/classical_rl/).
The six additional shared themes are also flat Python packages directly under
`dl_utils/`; there is no umbrella `rl/` package or nested theme hierarchy.

## Results and interpretation

Every invocation creates a new output directory under
`output/reinforcement_learning/`, preserving prior results. Configuration,
runtime versions, exact random-stream recipes, raw observations or
reconstructible trajectories, per-run finals, source snapshots, and figures
make the results inspectable. The [protocol guide](1.0_classical_rl/README.md)
describes the stationary bandit's existing format and the other entries'
shared reporting format.

New deep branches also preserve complete checkpoint state, actual resumed
updates and independent loaded-policy evaluation at declared boundaries.
Without saved environment state they do not claim arbitrary-step exact
continuation. Frozen data never receives evaluation transitions. The local
`output/reinforcement_learning/remaining_rl_results.json` indexes the verified
remaining-route invocations; it is a generated local record.

Quantile bands describe independent complete learning or search/evaluation
runs; individual correlated time steps are not independent replications.
DP/reference calculations are deterministic. Search does not train a global
policy, and Baird's increasing error is an intentional instability result.
These controlled tasks establish mechanisms, not general algorithm rankings.

Companion theory remains the read-only `reading-guide` series: 7.1/7.1a for
dependencies/scope, 7.2b–7.2g for classical mechanisms, latest 7.3a–7.3e for
deep value/policy/PPO/DDPG-TD3/SAC, 7.4a–7.4f for the selected branches, and
7.5 for data/evaluation. These text labels introduce no
sibling-repository runtime dependency. Return to the
[repository guide](../README.md#repository-guide) for the other lesson families.
