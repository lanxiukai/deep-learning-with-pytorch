# Reinforcement-learning implementation record

The classical foundation is committed separately. This record preserves the
ten explicitly selected implementation groups below; directory order is thematic.
Phases A/B describe their implementation history, not theory 7.1's curriculum
stages A–E. Theory remains read-only and is never a runtime dependency.

Curriculum synchronization uses the read-only source
`ai-notebooks@2367d4b7a05e7ee127c70ce424f3dcd1db4ca339`,
especially 7.1 sections 2–3 and 7.1a sections 1–2. It updates the
[learning route and return reading](README.md#learning-route-and-return-reading)
while retaining implementation choices, all 39 entries and the historical
validation/results below. Gaussian-policy foundations and SAC's UTD/stability
bridge introduce no additional selected experiment in this synchronization.

| Phase | Selected group | Code ownership / entry | Status |
|---|---|---|---|
| A | 1: DQN/DDQN with independent dueling/PER | `deep_rl`, `2.0_deep_rl/1.0_dqn.py` | Complete core; 29 shared tests passed; all five variants x two seeds ran, resumed and evaluated |
| A | 2: REINFORCE / learned baseline / one-step A2C | `deep_rl`, `2.0_deep_rl/2.0_policy_gradient.py` | Complete core; all three methods x two seeds ran; one A2C seed has no measured gain |
| A | 3: GAE / PPO-Clip | `deep_rl`, `2.0_deep_rl/3.0_ppo.py` | Complete core; two seeds ran with frozen-label/end-mask and actual resumption checks |
| A | 4: DDPG / TD3 / continuous SAC | `deep_rl`, `2.0_deep_rl/4.0_continuous_control.py` | Complete core; all three x two seeds ran; one TD3 failure retained |
| B | 5: BC / PPO-GAIL | `imitation_learning`, `3.0_imitation_learning/`; core execution owner | Implemented; 13 branch tests; expert data + two-seed resumed runs complete; one GAIL seed remains weak |
| B | 6: IQL / continuous SAC-CQL | `offline_rl`, `4.0_offline_rl/`; core execution owner | Implemented; same-log BC/IQL/CQL/beta-zero SAC x two seeds ran; short offline methods do not beat BC |
| B | 7: PETS / MBPO | `model_based_rl`, `5.0_model_based_rl/`; planning execution owner | Implemented; 10 tests and two-seed runs complete; MBPO does not improve over short-budget SAC |
| B | 8: goal-conditioned TD3 / HER | `goal_conditioned_rl`, `6.0_goal_conditioned_rl/`; Dreamer execution owner | Implemented; 11 tests and four resumed default runs complete; no reliable goal-learning improvement |
| A/B | 9: fixed-version DreamerV3 | `model_based_rl/dreamer*.py`, `5.0_model_based_rl/3.0_dreamerv3.py` | Implemented; 25 tests and two real 3,000-step resumed runs; no reliable memory benefit yet |
| A/B | 10: Diffusion Policy / full flow BC / FQL | `generative_policies`, `7.0_generative_policies/` | Implemented; 14 tests and three-seed comparisons plus verified resumed-update fixtures; FQL underperforms its Gaussian/full-flow baselines |

## Stable interfaces

- `deep_rl.environments.ContinuousControl`: four float32 observations
  `[position_x,position_y,velocity_x,velocity_y]`, two bounded force actions,
  default bounds `[-1,-0.5]..[1.5,1]`, analytic `expert`, vectorized
  `transition_fn`, `reward_fn(obs,actions,next_obs)` and
  `termination_fn(next_obs)`. Failure terminates; the external horizon truncates.
- All environments use `reset(seed=None)->observation` and
  `step(action)->(real_next_observation,reward,terminated,truncated,info)`, never
  auto-reset. Discrete tasks expose `observation_dim`, `discrete=True`,
  `num_actions`; continuous tasks expose `action_dim`, `action_low/high`.
- Replay fields are `obs,actions,rewards,next_obs,terminated,truncated`.
  Observation tensors are `[B,O]`; continuous actions `[B,A]`, discrete actions
  `[B]` int64; rewards/masks/importance weights `[B,1]`. PER returns probabilities
  and indices and normalizes IS weights using the replay-global maximum.
- Squashed Gaussian policies return environment actions and joint environment
  log densities `[B,1]`, including stable tanh and every affine action scale.
- Shared fixed logs use `observations,actions,rewards,next_observations,
  terminated,truncated,episode_ids,split`; whole trajectories define splits.
  Normalization fits training data only. Offline evaluation never enters data.
- Checkpoints retain model/target/optimizer/replay/counters/RNG state at a
  declared episode or update boundary. Without an environment state snapshot,
  resumption begins a new explicitly seeded episode, not an arbitrary exact
  mid-episode continuation.

## Recorded validation and evidence requirements

All ten selected groups have implementation, mechanism checks and actual
short end-to-end evidence. At the recorded implementation-validation baseline,
the integrated suite passed 238 tests, including 136 classical regressions;
integrated Pyright reported zero errors. This curriculum review does not
refresh those historical test or performance records. Individual
performance limitations remain in the table and in
[IMPLEMENTATION_COVERAGE.md](IMPLEMENTATION_COVERAGE.md). This completion is
about the selected mechanisms and short-run evidence, not paper-scale scores.

Every algorithm must collect/read real trajectories, make multiple parameter
updates, save/load, perform an actual resumed update, and evaluate in independent
environments after loading. Mechanism/gradient/boundary tests complement these
runs. Representative comparisons use multiple independent seeds and preserve
all runs, counters and wall time. Short demonstrations are distinct from proof
of improvement or reproduction of paper-scale scores.

Update this table as implementations and evidence arrive. No selected group is
silently dropped because its mechanism or run is more demanding.
