# Selected reinforcement-learning coverage and evidence

This record covers all ten selected remaining groups, alongside the retained
21 classical entries. **Implementation**, **correctness checks**, **actual short
runs**, and **learning improvement** are separate claims. A data-preparation
script or an evaluation script is infrastructure, not another learning algorithm.

The recorded implementation-validation baseline passed **238 tests**:
136 classical regressions, 29 deep core, 25 Dreamer, 14 generative-policy,
13 imitation/offline, 10 model-based, and 11 goal-conditioned tests.
Integrated Pyright reported zero errors.
These checks complement actual trajectory collection/read, multiple optimizer
updates, checkpoint loading, declared-boundary resumed updates and independent
physical evaluation. They do not establish convergence or paper-scale results.

Theory labels below use the latest numbering: 7.3a DQN, 7.3b policy gradient,
7.3c PPO, 7.3d DDPG/TD3, 7.3e SAC; 7.4a–7.4f own the selected branches.
Theory sources remain read-only and are not runtime dependencies.

Curriculum synchronization is pinned to the read-only source
`ai-notebooks@2367d4b7a05e7ee127c70ce424f3dcd1db4ca339`,
7.1 sections 2–3 and 7.1a sections 1–2. The
[reading-route update](README.md#learning-route-and-return-reading) preserves
the existing implementation choices, entry files and historical result indexes;
it does not rerun default training/evaluation experiments or alter historical
results. Production algorithms and all 39 runnable entries are unchanged.

For this synchronization, the targeted regression passed **107 tests in
16.40 seconds**: 38 classical sampling, 25 classical foundations, 31 deep core
(including two new analytical gradient cases), and 13 imitation/offline tests.
The two cases contrast fixed-action score gradients with reparameterized action
gradients in the existing Git-ignored, local-only `tests/test_deep_rl.py`
convention. This current check is separate from the historical 238-test full
suite above; that full suite was not rerun for this synchronization.

```bash
uv run --locked --no-sync pytest -q \
  tests/test_classical_sampling.py tests/test_classical_foundations.py \
  tests/test_deep_rl.py tests/test_imitation_offline_rl.py
```

The 2,045 existing RL output/data files retained their recorded sizes and
modification times. No new experiment-result index is introduced by this review.

## Curriculum coverage boundaries

- Classical MC/control and on-policy multistep/traces remain implemented.
  Read 7.2d sections 1–4 before section 5 and 7.2e sections 1–4 before its
  section 5. Entry `3.2` covers full-trajectory MC importance sampling;
  `5.0/5.1/5.2` cover on-policy n-step/trace methods. Off-policy multistep
  TD/Sarsa is a theory return-reading topic, not implemented by those entries.
- Linear TD/Baird (`8.0/8.1`) supplies the numerical function-approximation
  base. Stability proofs and independent-successor/double-sampling issues in
  7.2g sections 2.2–2.3 remain theory deepening rather than extra model units.
  The selected MCTS branch is not a prerequisite for entering deep RL.
- Theory 7.3b section 1.3 now establishes categorical and raw diagonal-Gaussian
  policies before policy gradients. The standalone REINFORCE/baseline/A2C and
  PPO entries still train on discrete categorical tasks. Shared bounded-Gaussian
  utilities, continuous SAC and the existing continuous PPO-GAIL branch do not
  establish new standalone continuous REINFORCE/PPO training coverage.
- SAC 7.3e section 6 is a reading bridge about UTD and stability. Existing
  replay/counter/target checks concern the declared implementations. REDQ,
  CrossQ and Scaling CrossQ are not implemented or newly selected here.

## Algorithms, mechanisms and direct baselines

| Group / algorithm or component | Theory | Code entry | Checks and executed evidence | Improvement evidence / limits |
|---|---|---|---|---|
| 1: DQN and Double DQN | 7.3a | [DQN comparison](2.0_deep_rl/1.0_dqn.py) | Deep core tests; both baselines x seeds 7/19, 100 episodes plus two after fresh-object restore; independent loaded-policy evaluation | Both improve on finite-horizon balance; no general claim about Double DQN ranking |
| 1: independent dueling and PER increments | 7.3a plus fixed first-party extensions in [core guide](2.0_deep_rl/README.md) | [Five configured recipes](2.0_deep_rl/1.0_dqn.py) | Mean-advantage invariance; proportional probabilities/global IS normalization; detached refresh; all five recipes x two seeds | All ten final means 74.97–79.65; small custom task, not Atari reproduction |
| 2: REINFORCE | 7.3b sections 1–2 | [Policy gradient](2.0_deep_rl/2.0_policy_gradient.py) | Complete true-task returns, gamma^t episode sum; two actual resumed runs | Both seeds improve; a near-stable untrained seed has little room for gain |
| 2: learned-baseline REINFORCE | 7.3b section 3 | [Prior baseline](2.0_deep_rl/2.0_policy_gradient.py) | Prior-value snapshot before current return fitting; both seeds save/load/resume/evaluate | Both measured means improve; no same-sample refitted-baseline unbiasedness claim |
| 2: one-step advantage Actor–Critic | 7.3b section 4 | [Online A2C](2.0_deep_rl/2.0_policy_gradient.py) | Old one-step target; separate actor/value gradients; two seeds and actual resumed steps | One seed improves; the other 74.64 -> 73.73 has no measured gain and is retained |
| 3: GAE component | 7.3c section 1 | [Core primitive](../dl_utils/deep_rl/targets.py), [PPO](2.0_deep_rl/3.0_ppo.py) | Exact terminal/cutoff recursion tests; every saved default raw advantage/return rederived | A component, not a separately counted trained model |
| 3: PPO-Clip | 7.3c sections 2–4 | [PPO](2.0_deep_rl/3.0_ppo.py) | Signed clipping/shape checks, fixed old probabilities/value labels; two seeds x 10,752 real transitions, 32 resumed minibatch updates each | Final means 79.42/79.35; uniform rollout weighting explicitly differs from exact gamma^t initial-state weighting |
| 4: DDPG | 7.3d sections 1–3 | [Continuous comparison](2.0_deep_rl/4.0_continuous_control.py) | One critic; initialized/frozen actor/Q targets; actor retains dQ/da; two seeds x 6,120 real transitions with 120 resumed updates | Final means 46.35/51.74 improve on initialization on this nonlinear task |
| 4: TD3 | 7.3d sections 4–5 | [Full TD3](2.0_deep_rl/4.0_continuous_control.py) | Twin target minimum, separate target/behavior noise, critic-clock delay, exact actor/target counters after reload | One seed reaches 56.49; the other fails at -9.05. Both remain in the comparison |
| 4: continuous SAC | 7.3e | [Twin-Q automatic-temperature SAC](2.0_deep_rl/4.0_continuous_control.py) | Joint tanh/affine density, entropy-unit shift and temperature direction checks; two seeds, optimizer/temperature/replay/RNG recovery | Finals 55.16/56.21; normalized versus environment-unit entropy target is explicit |
| 5: BC on fixed expert trajectories | 7.4a section 1 | [Expert preparation](3.0_imitation_learning/0.0_prepare_expert.py), [BC](3.0_imitation_learning/1.0_bc.py) | One immutable 80-trajectory expert set, train-only normalization, 600+20 updates x two seeds; independent self-contained policy load | Finals 58.05/57.95; this expert-only set differs from the mixed offline log |
| 5: PPO-GAIL | 7.4a sections 2–4 and 7.3c | [GAIL](3.0_imitation_learning/2.0_gail.py) | Same expert set/capacity; expert1/policy0 balanced BCE; softplus proxy -> fixed GAE -> PPO; true-reward replacement leaves all optimized parameters identical | 2,816 real transitions/seed; final means 17.46/-19.44. One seed improves, another remains weak; proxy reward is not a control score |
| 6: IQL | 7.4b section 5 | [Offline comparison](4.0_offline_rl/1.0_offline_comparison.py) | Expectile and AWBC boundaries; actual first-update audit verifies V -> actor(updated V/old target Q) -> Q -> EMA; 620 updates x two seeds | Finals 3.89/4.61 do not beat same-log BC in this short budget |
| 6: continuous CQL | 7.4b sections 2–4 and 7.3e | [Full SAC-CQL](4.0_offline_rl/1.0_offline_comparison.py) | Actual uniform/current-policy/next-policy proposals all query Q at current states; own-source densities and log sample count; separate conservative coefficient/entropy temperature | Finals -35.29/-25.07. Full mechanism executes, but no successful offline improvement over BC is established |
| 6: same-log BC and coefficient-zero SAC baselines | 7.4a section 1 / 7.4b section 4 | [Shared-log direct controls](4.0_offline_rl/1.0_offline_comparison.py) | Identical immutable mixed data/splits, gamma .99, capacity, update budget; no training environment calls or evaluation feedback | BC 6.76/12.32; offline SAC -55.42/-28.13. These are retained failed/weak comparisons |
| 7: PETS, shooting and random controls | 7.4c sections 1–3 | [PETS](5.0_model_based_rl/1.0_pets.py), [mapping](5.0_model_based_rl/MODEL_BASED.md) | Ten model-based tests; probabilistic ensemble/variance, particle propagation, CEM and rolling replanning; two actual seeds with recovery and independent evaluation | 30-step means: CEM 28.17, random shooting 27.99, random action 9.48, expert 28.53; custom-task evidence only |
| 7: MBPO and no-model SAC | 7.4c section 4 / 7.3e | [MBPO](5.0_model_based_rl/2.0_mbpo.py), [mapping](5.0_model_based_rl/MODEL_BASED.md) | Real-only dynamics training, short branches from real replay, separate real/model pools and explicit mixture; k=0/1/3 x two seeds | Loaded means 20.93/20.89/19.75; no gain over the short-budget no-model control |
| 8: original-goal TD3 | 7.4d sections 1/4 and 7.3d | [Goal TD3/HER comparison](6.0_goal_conditioned_rl/1.0_td3_her.py) | Eleven goal tests; true horizon/time observation, full TD3, original-goal evaluation; two seeds x 3,000 real steps, actual midpoint restore | Final-goal success 0/0; retained failure, not a solved sparse-goal task |
| 8: future-goal HER | 7.4d sections 2–4 | [HER in the same TD3 loop](6.0_goal_conditioned_rl/1.0_td3_her.py) | Same-episode future k>=t+1, unchanged physical state/action, both goal inputs/reward/success/end recomputed; 0.8 relabel probability; matched budgets | Final-goal success .0333/.0333, below stronger initial behavior in this short comparison; no reliable learning benefit |
| 9: fixed-version DreamerV3 teaching implementation | 7.4e | [Dreamer entry](5.0_model_based_rl/3.0_dreamerv3.py), [full version/gradient mapping](5.0_model_based_rl/DREAMERV3.md) | 25 tests; categorical RSSM/reset, prediction/imagination/loss/optimizer paths, sequence replay, REINFORCE actor and real-replay value auxiliary; two 3,000-step runs, 1,122 joint updates/600 after restore each | Final success .61/.55, memory-reset .61/.56: no reliable memory benefit yet. Low-dimensional short runs are not Dreamer benchmark reproduction |
| 10: action-block Diffusion Policy | 7.4f diffusion sections | [Training](7.0_generative_policies/1.0_diffusion_policy.py), [independent execution](7.0_generative_policies/3.0_evaluate_diffusion_policy.py) | Fourteen generative tests; causal observation windows, temporal 1D FiLM U-Net, real noising/full reverse sampling, full block/execution-window separation; three-seed comparison plus verified resumed-update fixtures | Independent success 58.33% versus Gaussian 38.89% at execution length 3; limited custom detour evidence |
| 10: Gaussian action-block BC control | 7.4a / 7.4f | [Same action-block comparison](7.0_generative_policies/1.0_diffusion_policy.py) | Same demonstrations/history/prediction block/update budget; parameters 27,736 versus diffusion 27,826 | Fixed-variance Gaussian bounded mean; capacity matching does not prove identical optimization difficulty |
| 10: full flow BC teacher | 7.4f flow sections | [Flow training](7.0_generative_policies/2.0_fql.py), [loaded full integration](7.0_generative_policies/4.0_evaluate_fql.py) | Complete flow-matching model and 10-step Euler policy; independent parameters and gradients; three-seed comparison/recovery fixtures | Independent mean 36.57; a complete integrated policy, not a one-step regression substitute |
| 10: FQL and required mechanism controls | 7.4f FQL sections | [FQL/student/ablations](7.0_generative_policies/2.0_fql.py), [independent evaluation](7.0_generative_policies/4.0_evaluate_fql.py), [fixed-source mapping](7.0_generative_policies/IMPLEMENTATION_MAPPING.md) | Full teacher integration, matched latent one-step student, twin current/target Q, mean aggregation and gradient boundaries; no-Q/independent-noise controls; deployment uses only the student | Independent FQL mean 24.79 is below Gaussian 52.29 and full flow 36.57. No superiority claim; all ablations retained |

## Shared data and baseline distinctions

- Expert imitation data: 80 complete trajectories, 4,800 transitions, 56/12/12
  trajectory split; BC and GAIL use the identical fixed expert set. GAIL's
  additional online interactions are separately counted.
- Shared offline/FQL data: 120 mixed-quality complete trajectories, 6,639
  transitions, 84/18/18 trajectory split. All normalization and optimization
  batches use the train split. Evaluation data/rewards never flow back into it.
- Diffusion demonstrations: independent multimodal detour task and causal
  action blocks; this preparation is data infrastructure, not another algorithm.
- The same-log BC in the IQL/CQL entry uses a **state-dependent squashed
  Gaussian**. FQL's Gaussian BC uses a **fixed-variance Gaussian with bounded
  mean**. They share the immutable mixed log but are not identical BC
  parameterizations; their scores must not be presented as repeated estimates
  of one identical baseline. Expert-only BC uses a different dataset again.

## Recovery and result provenance

The core and imitation/offline defaults explicitly save, construct fresh
objects, restore optimizer/RNG/counters/replay as applicable, make real resumed
updates and evaluate independently after final loading. Dreamer, model-based and
goal branches retain their own declared recovery protocols. Generative default
comparisons save/load and independently evaluate three training seeds; resumed
updates are established by executed recovery fixtures, not assumed to happen
automatically in every default training run.

No unsaved environment implies arbitrary-step exact continuation. Collector
cutoffs preserve true successors and allow bootstrap while stopping reset-crossing
recurrences. Goal success and true horizon semantics are explicit; offline
logs never grow during training. Model-generated transitions, optimizer steps,
candidate/model/generation calls, real interactions, evaluation calls and wall
time are separately reported where they occur.

The local `output/reinforcement_learning/remaining_rl_results.json` indexes
verified remaining-route invocations and detailed costs. Existing classical
results are indexed separately in `output/reinforcement_learning/classical_rl_results.json`.
These are generated local records, with earlier runs/source snapshots retained.
Tracked source navigation does not require their presence in a fresh clone.

The executed tests are `test_deep_rl.py`, `test_imitation_offline_rl.py`,
`test_model_based_rl.py`, `test_goal_conditioned_rl.py`, `test_dreamerv3.py` and
`test_generative_policies.py`, plus the retained classical suite under the
repository's existing local-only `tests/` convention. The exact fixed recipes,
raw outputs, version/gradient mappings and limitations are linked from each
theme README. Large-scale environments, long-budget optimization and paper
benchmark reproductions remain unexecuted; no formal unit is replaced by a
random-tensor-only demonstration or left as a placeholder.
