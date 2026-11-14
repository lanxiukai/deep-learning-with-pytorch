# Deep Learning with PyTorch

An educational repository for introductory deep learning, generative AI, and
reinforcement learning, with PyTorch lessons alongside small classical
experiments. Lessons are organized in a suggested reading order; shared utilities
and operational workflows live outside the lesson directories so their behavior
remains explicit and reusable.

## Quick start

The project uses a locked, project-local uv environment:

```bash
uv sync --locked
uv run --locked --no-sync python tool_scripts/pytorch_test.py
```

The second command is a read-only check of the installed PyTorch/CUDA runtime.
Python is pinned by [`.python-version`](.python-version), direct dependencies
by [`pyproject.toml`](pyproject.toml), and exact resolution by
[`uv.lock`](uv.lock).

## Repository guide

| Goal | Authoritative entry point |
|---|---|
| Follow the core deep-learning lessons | [`deep_learning/`](deep_learning/) |
| Follow the generative-model lessons | [GAN](visual_generation/1.0_generative_adversarial_network/), [VAE](visual_generation/2.0_variational_autoencoder/), [diffusion/flow foundations](visual_generation/3.0_diffusion_model/), or [modern visual generation](visual_generation/4.0_modern_visual_generation/) |
| Follow the reinforcement-learning lessons | [`reinforcement_learning/`](reinforcement_learning/) |
| Find or modify shared utilities | [`dl_utils/README.md`](dl_utils/README.md) |
| Prepare datasets or run repository tools | [`tool_scripts/README.md`](tool_scripts/README.md) |
| Check supported GPUs and prepare a cloud host | [`tool_scripts/cloud_gpu/README.md`](tool_scripts/cloud_gpu/README.md) |
| Inspect dependencies and tooling | [`pyproject.toml`](pyproject.toml) |

Lesson numbers organize topics and entries; each guide states the reading and
execution dependencies. Their numbers do not correspond directly to book chapters.
Consult each script's module docstring and configuration for its required data
and prerequisite checkpoints. Diffusion quality evaluation requires the optional
dependencies installed by `uv sync --locked --extra diffusion`.

## Reinforcement learning

The [RL lessons](reinforcement_learning/) cover classical prediction/control,
deep control, imitation, fixed-log learning, learned-model planning,
goal-conditioned control, generative policies, search/self-play and cooperative
multi-agent learning.
All supplied short demonstrations use the existing locked CPU environment;
custom tasks require no Gym installation, external data download or GPU.

The 46 numbered entries are grouped by teaching topic. Shared modules follow
reuse boundaries instead of mirroring each lesson directory.

| Teaching directory | Entries | Contents |
|---|---:|---|
| [1.0 tabular foundations](reinforcement_learning/1.0_tabular_foundations/) | 11 | Bandits, dynamic programming, MC prediction/control and one-step TD control |
| [2.0 multistep and approximation](reinforcement_learning/2.0_multistep_and_approximation/) | 8 | Multistep returns, eligibility traces, off-policy correction, linear TD and batch value learning |
| [3.0 deep control](reinforcement_learning/3.0_deep_control/) | 8 | DQN variants, policy gradients, PPO, continuous control, HER and cooperative value decomposition |
| [4.0 imitation and offline learning](reinforcement_learning/4.0_imitation_and_offline/) | 5 | Expert/mixed datasets, BC/GAIL and offline IQL/CQL comparisons |
| [5.0 generative policies](reinforcement_learning/5.0_generative_policies/) | 5 | Demonstrations, Diffusion Policy/FQL training and separate evaluation |
| [6.0 models and planning](reinforcement_learning/6.0_models_and_planning/) | 9 | Dyna, rollout/MCTS, PETS/MBPO, DreamerV3 and AlphaZero |

Numbers organize entries within each topic. Dyna and known-rule search can be
read after tabular control; the learned-model methods use their own deep-RL
prerequisites. Core/optional scope remains attached to individual methods.

Configure the entry's constants, then run it from the repository root:

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_tabular_foundations/1.0_bandit_comparison.py
uv run --locked --no-sync python reinforcement_learning/3.0_deep_control/3.0_ppo.py
uv run --locked --no-sync python reinforcement_learning/4.0_imitation_and_offline/2.0_prepare_dataset.py
uv run --locked --no-sync python reinforcement_learning/4.0_imitation_and_offline/2.1_offline_comparison.py
```

The reading navigation follows `ai-notebooks@16ff2bc`, specifically
`notebooks/ai-learning/reading-guide/7-reinforcement-learning/7.1-rl-technical-map.md`
and `7.1a-rl-implementation-plan.md`. That repository is a read-only theory
source, not a runtime dependency. Existing code IDs and output paths stay
independent of theory document numbers. Experiment output paths, algorithm
seed IDs and historical source snapshots retain their original identities.

**Theory scope and implementation status are separate.** `(Optional)` below
corresponds to the guide's `（选学）` marker. It applies to the named document or
component, not automatically to every method sharing a script. Required theory
does not create an obligation to add code or run training; implemented optional
methods and historical results remain available. The guide marks 18 complete
documents optional (7.2h, 7.3f–7.3i and 7.4a–7.4m), plus selected sections of
otherwise core documents; its 7.1 section 0 is authoritative for that distinction.

The main theory route is 7.2a–7.2g, then both DQN and policy-gradient foundations
in 7.3a–7.3e, with 7.5 evaluation alongside them. Both DDPG/TD3 and SAC belong
to that route, although they have independent prerequisites. Linear-TD
stability and double sampling remain common theory. Classical examples supply
the mechanism base; the later emphasis is on deep RL since 2013.

| Existing entry or group | Current theory and scope | Implemented comparison |
|---|---|---|
| [Tabular foundations](reinforcement_learning/1.0_tabular_foundations/), [multistep/approximation](reinforcement_learning/2.0_multistep_and_approximation/), [planning](reinforcement_learning/6.0_models_and_planning/) | 7.2b–7.2g main route, with the component exceptions below | Retained classical algorithms, including Dyna-Q, linear TD and Baird |
| [3.2 Off-policy MC](reinforcement_learning/1.0_tabular_foundations/3.2_off_policy_mc.py) | 7.2d sections 5.1–5.2 core; backward control in 5.3 (Optional) | Ordinary/weighted fixed-policy prediction and backward MC control |
| [1.3 Action traces](reinforcement_learning/2.0_multistep_and_approximation/1.3_sarsa_lambda.py) | Sarsa(lambda), 7.2e section 4.3 core; Watkins comparison in 6.1 (Optional) | Sarsa(0)/Sarsa(lambda), Q-learning/Watkins Q(lambda) |
| [1.4 Off-policy multistep (Optional)](reinforcement_learning/2.0_multistep_and_approximation/1.4_off_policy_multistep.py) | 7.2e sections 5–6 (Optional) | Fixed-policy Expected Sarsa, n-step IS, Tree Backup and Retrace; no improving-target Retrace controller |
| [1.1 Dyna-Q+ (Optional)](reinforcement_learning/6.0_models_and_planning/1.1_dyna_q_plus.py), [1.2 prioritized sweeping (Optional)](reinforcement_learning/6.0_models_and_planning/1.2_prioritized_sweeping.py) | Search-control extensions, 7.2f section 2.4 (Optional) | Changed models/exploration and allocation of planning updates |
| [2.0 rollout (Optional)](reinforcement_learning/6.0_models_and_planning/2.0_rollout.py), [2.1 MCTS (Optional)](reinforcement_learning/6.0_models_and_planning/2.1_mcts.py) | 7.2f sections 3–5 (Optional) | Known-rule decision-time search; not a prerequisite for all deep methods |
| [2.2 Batch value learning (Optional)](reinforcement_learning/2.0_multistep_and_approximation/2.2_batch_value_learning.py) | Empirical LSTD in 7.2g section 2.4 and 7.2h (Optional) | Fixed-data LSTD/TD prediction; LSTDQ/LSPI and tabular FQI control |
| [1.0 DQN](reinforcement_learning/3.0_deep_control/1.0_dqn.py) | DQN/DDQN core; Dueling/PER in 7.3a sections 3.2–3.3 (Optional) | Independent structure and replay variants retained |
| [2.0 policy gradient](reinforcement_learning/3.0_deep_control/2.0_policy_gradient.py), [3.0 PPO](reinforcement_learning/3.0_deep_control/3.0_ppo.py), [4.0 continuous control](reinforcement_learning/3.0_deep_control/4.0_continuous_control.py) | Core portions of 7.3b–7.3e | REINFORCE, learned baseline, one-step AC, GAE/PPO, DDPG/TD3/SAC |
| [1.1 QR-DQN (Optional)](reinforcement_learning/3.0_deep_control/1.1_qr_dqn.py) | `7.3f-distributional-value-learning.md` (Optional) | Quantile versus scalar DQN; does not include TQC |
| [1.2 DRQN (Optional)](reinforcement_learning/3.0_deep_control/1.2_drqn.py) | `7.3g-recurrent-value-learning.md` (Optional) | Whole-episode LSTM replay, current-observation baseline and memory-reset ablation |

MC prediction/control connects to TD control before returning to off-policy MC;
on-policy multistep methods and traces precede optional off-policy corrections.
Dyna can be studied after tabular control. QR-DQN and DRQN are parallel branches
after DQN, and batch value learning is a background branch after linear TD.
The policy-gradient comparison's historical `a2c` result key still means
single-environment, one-step advantage actor-critic. Synchronous multistep A2C
in 7.3b section 4.3 is **core theory but not implemented here**; it remains an
implementation candidate, separate from optional A3C/V-trace.

The following direction navigation uses the current **theory** order and maps
it to the six code topics. It distinguishes implemented methods from new
candidates. All rows inherit `(Optional)`; data preparation and evaluation
entries belong to their direction and keep their declared prerequisites.

| Current theory document (Optional) | Existing code | Candidate additions, not implemented |
|---|---|---|
| `7.4a-imitation.md` | [4.0 imitation, entries 1.x](reinforcement_learning/4.0_imitation_and_offline/): BC/GAIL | DAgger |
| `7.4b-offline-rl.md` | [4.0 offline RL, entries 2.x](reinforcement_learning/4.0_imitation_and_offline/): BC/IQL/CQL/offline SAC | Cal-QL, compared with CQL fine-tuning from the same initialization; TD3+BC |
| `7.4c-decision-transformer.md` | No sequence-return policy entry | Decision Transformer, with same-trajectory BC and removed-return-conditioning controls |
| `7.4d-generative-policies-and-flow-q-learning.md` | [5.0 generative policies](reinforcement_learning/5.0_generative_policies/): Diffusion Policy/FQL | Existing optional mechanism diagnostics remain candidates |
| `7.4e-goal-her.md` | [3.0 goal-conditioned control, entry 5.0](reinforcement_learning/3.0_deep_control/5.0_td3_her.py): TD3 with/without HER | Fixed options and reach/hold diagnostics |
| `7.4f-deep-exploration-rnd.md` | No intrinsic-reward entry | RND on PPO, compared with the same external-reward-only PPO |
| `7.4g-options-and-option-critic.md` | No learned-option entry | Option-Critic, compared with fixed options or primitive-action AC |
| `7.4h-model-based-rl.md` | [6.0 entry 3.0 PETS](reinforcement_learning/6.0_models_and_planning/3.0_pets.py), [entry 4.0 MBPO](reinforcement_learning/6.0_models_and_planning/4.0_mbpo.py) | Model/planning/reward diagnostic controls |
| `7.4i-latent-world-models-and-dreamerv3.md` | [6.0 entry 5.0](reinforcement_learning/6.0_models_and_planning/5.0_dreamerv3.py): DreamerV3 | Additional memory/model diagnostics |
| `7.4j-td-mpc2.md` | No TD-MPC2 entry | TD-MPC2, compared with same-task SAC/TD3 and its policy without planning |
| `7.4k-search-and-self-play.md` | [6.0 self-play, entry 6.0](reinforcement_learning/6.0_models_and_planning/6.0_alphazero.py): AlphaZero, network-only and pure MCTS | Existing small-game scope retained |
| `7.4l-muzero.md` | No learned-search-model entry | MuZero, with direct-network/no-search controls and explicit known-rule information differences |
| `7.4m-cooperative-multi-agent-rl.md` | [3.0 cooperation, entry 6.0](reinforcement_learning/3.0_deep_control/6.0_value_decomposition.py): independent DQN/VDN/QMIX | MAPPO, compared with independent PPO under matched local actor information |

Cal-QL and Decision Transformer candidates need explicit return and ending
conventions. The existing mixed-control log contains external cutoffs and does
not automatically supply complete-return reference values or return-to-go labels.

Additional modern candidates are **TQC** (7.3f section 7: pooled quantile
critic targets versus SAC), **DrQ-v2** (`7.3h-drq-v2.md`: the same pixel task
without augmentation), and **MPO** (`7.3i-mpo.md`: E/M policy improvement versus
an ordinary actor update), all `(Optional)`. Recording these candidates does
not create new scripts, packages or training claims. C51/IQN/Rainbow, R2D2,
neural FQI/NFQ, true-online TD, Q(sigma), V-trace and the other previously
unimplemented alternatives remain outside current code coverage.

Numbered scripts own
their collection, targets, losses and updates; shared themes remain flat under
[`dl_utils/`](dl_utils/README.md). Configuration, seeds, counters, checkpoints,
source evidence, raw results and plots are preserved in unique directories
under `output/reinforcement_learning/`. Declared recovery boundaries include
actual resumed updates; unsaved environments do not imply arbitrary-step exact
continuation. Short-run results and weaknesses remain distinct from paper-scale
reproductions. Existing classical results and source snapshots are retained.

## Modern visual generation

The [modern lessons](visual_generation/4.0_modern_visual_generation/) contain
complete training and generation entries for all eight units, including the
optional branches. Their script numbers are entry identifiers; prerequisites
determine execution order.

| Unit | Training entries | Generation / evaluation | Prerequisites and controls |
|---|---|---|---|
| Core: LDM | [1.0 codec](visual_generation/4.0_modern_visual_generation/1.0_kl_autoencoder.py), [1.2 LDM](visual_generation/4.0_modern_visual_generation/1.2_latent_diffusion.py) | [1.1 reconstruction](visual_generation/4.0_modern_visual_generation/1.1_kl_autoencoder_evaluation.py), [1.3 generation](visual_generation/4.0_modern_visual_generation/1.3_latent_diffusion_evaluation.py) | Train the codec first; train `CLASS_CONDITIONAL=True` and `False` independently |
| Core: EDM | [2.0](visual_generation/4.0_modern_visual_generation/2.0_edm.py) | [2.1](visual_generation/4.0_modern_visual_generation/2.1_edm_evaluation.py), [2.2 solver comparison](visual_generation/4.0_modern_visual_generation/2.2_solver_comparison.py) | Pixel-space denoiser; compare Heun and DPM-Solver++ with matched network evaluations |
| Core: DiT | [3.0](visual_generation/4.0_modern_visual_generation/3.0_dit.py) | [3.1](visual_generation/4.0_modern_visual_generation/3.1_dit_evaluation.py) | Frozen codec; epsilon and learned-variance heads; independent RoPE/QK normalization controls |
| Core: SiT/REPA | [4.0 SiT](visual_generation/4.0_modern_visual_generation/4.0_sit.py), [4.2 REPA](visual_generation/4.0_modern_visual_generation/4.2_sit_repa.py) | [4.1](visual_generation/4.0_modern_visual_generation/4.1_sit_evaluation.py), [4.3](visual_generation/4.0_modern_visual_generation/4.3_sit_repa_evaluation.py) | Frozen codec; matched backbone/time settings; REPA also needs frozen DINOv2 weights |
| Optional: SR3/CDM | [5.0 regression](visual_generation/4.0_modern_visual_generation/5.0_sr_regression.py), [5.2 SR3](visual_generation/4.0_modern_visual_generation/5.2_sr3.py), [5.4 CDM](visual_generation/4.0_modern_visual_generation/5.4_sr3_cdm.py) | [5.1](visual_generation/4.0_modern_visual_generation/5.1_sr_regression_evaluation.py), [5.3](visual_generation/4.0_modern_visual_generation/5.3_sr3_evaluation.py), [5.5](visual_generation/4.0_modern_visual_generation/5.5_sr3_cdm_evaluation.py) | 64-to-128px observations; aligned/shuffled/removed condition training; independent CDM label and augmentation controls |
| Core: consistency distillation | [6.0](visual_generation/4.0_modern_visual_generation/6.0_consistency_distillation.py) | [6.1](visual_generation/4.0_modern_visual_generation/6.1_consistency_distillation_evaluation.py) | Trained conditional EDM; compare student one/few steps with full and directly reduced teacher sampling |
| Optional: iMF | [7.0](visual_generation/4.0_modern_visual_generation/7.0_improved_mean_flow.py) | [7.1](visual_generation/4.0_modern_visual_generation/7.1_improved_mean_flow_evaluation.py) | Frozen codec; boundary-reuse baseline, then auxiliary-head, guidance, weighting and conditioning controls |
| Optional: DMD2 | [8.0](visual_generation/4.0_modern_visual_generation/8.0_dmd2.py) | [8.1](visual_generation/4.0_modern_visual_generation/8.1_dmd2_evaluation.py) | Trained conditional EDM; train each `STUDENT_STEPS` grid separately; auxiliary score and GAN updates are retained |

Prepare AFHQv2 with the [dataset tool](tool_scripts/README.md#afhqv2-for-diffusion-and-modern-generation)
and train the [4.1 clean category evaluator](visual_generation/3.0_diffusion_model/4.1_class_evaluator.py)
before conditional quality evaluation. LPIPS weights are required for codec
training/reconstruction evaluation. Configure each entry's constants, then run
it from the repository root, for example:

```bash
uv run --locked --no-sync python visual_generation/3.0_diffusion_model/4.1_class_evaluator.py
uv run --locked --no-sync python visual_generation/4.0_modern_visual_generation/1.2_latent_diffusion.py
uv run --locked --no-sync python visual_generation/4.0_modern_visual_generation/1.3_latent_diffusion_evaluation.py
```

The evaluator entry owns its model, loaders and training settings, and writes
`output/diffusion/classifiers/clean/latest.pth` plus held-out classification reports.
Both classifier training entries share `output/diffusion/classifiers/`, using
`noisy/` and `clean/` subdirectories. VP classifier-guided generation reports go
to `output/diffusion/vp-sde/evaluation_cg_<split>/`.
Both generation series select these weights through `CLASS_EVALUATOR`.
It defaults to validation images; use `SPLIT="test"` only for the final report.
Its clean-image classifier is independent of the foundation VP guidance
classifier. The shared [classifier module](dl_utils/diffusion/classifiers.py)
provides reusable training and evaluation functions without run configuration.

Give each training recipe its own `OUTPUT_DIR`. Modern training writes
`latest.pth` for inference and `training.pth` for epoch-boundary recovery,
including online/EMA/auxiliary models, optimizers, RNG, metric history and the
recipe. Modern exports use the current checkpoint format: snapshot identity,
algorithm recipe and applicable codec/teacher references are required fields.
To resume, set `RESUME_FROM` to `training.pth` and `EPOCHS` to the desired
total; the data, model and optimizer recipe must match. Latent runs preserve
their exact `codec.pth` beside the generator. Evaluation uses that copy by
default; when resuming after the original codec path has changed, point the
training entry's `CODEC_CHECKPOINT` to the preserved copy.

SiT's `TIME_DISTRIBUTION` and `TIME_SHIFT` change the training-time density;
the network still predicts velocity in actual time. Its SDE endpoint and noise
strength are explicit evaluation settings. For iMF, start with
`AUXILIARY_HEAD=False`, `GUIDANCE_ENABLED=False`, `ADAPTIVE_EXPONENT=0` and
`CONDITIONING="adaln"`. Auxiliary-head runs require a positive auxiliary loss;
guided runs also need label dropout. Change one component per separate run and
compare against SiT using the same codec, data and budget.

For an SR cascade, train the foundation
[conditional DDPM](visual_generation/3.0_diffusion_model/2.0_class_conditional_ddpm.py)
with `IMAGE_SIZE=64` and its own output directory, then select it through
`LOW_CHECKPOINT`. Generated or transformed conditions receive distribution and
observation-consistency metrics; paired PSNR/LPIPS apply only to aligned real
observations. CD and DMD preserve `teacher.pth` beside their students and verify
its recorded identity during comparison. To resume after the original teacher
has changed, select the preserved copy through `TEACHER_CHECKPOINT`.

Evaluation writes samples, scalar metrics, per-class metrics for conditional
generation, and `protocol.json` with the recipe, actual per-image network
evaluations and sampling time. Each batch uses `SEED + batch_index` so different
sampler budgets retain matched starting noise. Decoding and cascade stages are
counted separately. Completed previous evaluations are retained in `.run-NNN` sibling
directories. Offline synthetic tests establish execution, gradient and recovery
contracts; real training and fixed-protocol quality comparisons establish model
performance. Mechanism-only reading comparisons such as RAE, JiT, Self-Flow,
CT/sCM/rCM and IMM are separate from these eight implemented units.

## Development checks

Run checks from the locked project environment:

```bash
uv run --locked --no-sync ruff check .
uv run --locked --no-sync ruff format --check .
uv run --locked --no-sync pyright
```

## References

- [Dive into Deep Learning](https://d2l.ai) — Aston Zhang et al.
- [Deep Learning](https://www.deeplearningbook.org) — Ian Goodfellow, Yoshua
  Bengio, and Aaron Courville.
- [Deep Generative Modeling](https://link.springer.com/book/10.1007/978-3-031-64087-2) —
  Jakub M. Tomczak.
- [Learn Generative AI with PyTorch](https://www.manning.com/books/learn-generative-ai-with-pytorch) —
  Mark Liu.
