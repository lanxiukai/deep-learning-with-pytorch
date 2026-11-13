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

Configure the entry's constants, then run it from the repository root:

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/1.0_bandit_comparison.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/3.0_ppo.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/0.0_prepare_dataset.py
uv run --locked --no-sync python reinforcement_learning/4.0_offline_rl/1.0_offline_comparison.py
```

The incremental lessons follow the implementation choices in
`ai-notebooks@feec2339a` (RL guide 7.1a). The guide is a read-only theoretical
source, not a runtime dependency. These entries use the existing environment
and run independently from the repository root:

| Entry | Mechanism and direct comparison | Reading prerequisite |
|---|---|---|
| [5.3 Sarsa traces](reinforcement_learning/1.0_classical_rl/5.3_sarsa_lambda.py) | Sarsa(lambda) and Watkins Q(lambda), with Sarsa(0) and Q-learning baselines | Sarsa, then n-step methods and TD(lambda) |
| [5.4 Off-policy multistep](reinforcement_learning/1.0_classical_rl/5.4_off_policy_multistep.py) | Fixed-policy prediction: Expected Sarsa, ordinary n-step importance sampling, Tree Backup and Retrace | On-policy multistep methods, then off-policy MC |
| [8.2 Batch value learning](reinforcement_learning/1.0_classical_rl/8.2_batch_value_learning.py) | Fixed-data LSTD versus TD prediction; LSTDQ/LSPI versus tabular FQI control | Linear TD and projected Bellman equations |
| [1.1 QR-DQN](reinforcement_learning/2.0_deep_rl/1.1_qr_dqn.py) | Quantile return representation versus scalar DQN | DQN; independent of recurrent value learning |
| [1.2 DRQN](reinforcement_learning/2.0_deep_rl/1.2_drqn.py) | Whole-episode replay and LSTM memory versus current-observation DQN and a memory-reset ablation | DQN and recurrent networks; independent of QR-DQN |
| [1.0 AlphaZero](reinforcement_learning/8.0_search_and_self_play/1.0_alphazero.py) | Policy/value self-play, network-only action and fixed-budget MCTS | Classical MCTS, policy improvement and neural regression |
| [1.0 Cooperative value decomposition](reinforcement_learning/9.0_cooperative_multi_agent/1.0_value_decomposition.py) | Independent DQN, VDN and QMIX with the same local execution information | DQN and cooperative task/information definitions |

The classical reading route connects MC prediction/control to TD control before
returning to off-policy MC; on-policy multistep methods and traces precede
off-policy corrections. Dyna and search are branches after tabular control.
Batch value learning branches from linear approximation, while QR-DQN and DRQN
branch independently from DQN. The script numbers identify entries rather than
requiring every branch before policy-gradient methods.

These are selected implementations, not a claim to cover every name in the
theoretical history. C51/IQN/Rainbow, R2D2, neural FQI/NFQ, true-online TD,
Q(sigma), synchronous multistep A2C/V-trace, MuZero and MAPPO remain outside
this increment, as do optional
DAgger, TD3+BC and fixed-options experiments. Earlier implementations and their
historical results remain available.

The policy-gradient comparison's historical `a2c` result key denotes its
single-environment, one-step advantage actor-critic; it does not add the
guide's synchronous multistep A2C procedure. Retrace here evaluates a fixed
target policy, while the separate trace-control entry improves its policy.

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
