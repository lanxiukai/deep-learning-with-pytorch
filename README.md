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

The [RL lessons](reinforcement_learning/) follow the scope of
`ai-notebooks@a9023af`: classical small experiments, DQN/Double DQN,
REINFORCE → learned baseline → Actor–Critic, and GAE/PPO. SAC, same-log BC/IQL
and small-board MCTS/AlphaZero are three independent optional routes.
The exploration and PPO teaching details also follow the later 7.2b, 7.3c and 7.5
clarifications at `ai-notebooks@9313f2c`.
The authoritative theory entries are `7.1-rl-technical-map.md` and
`7.1a-rl-implementation-plan.md` under
`notebooks/ai-learning/reading-guide/7-reinforcement-learning/` in that
read-only source repository. It is not a runtime dependency.

The 43 entries are organized in six teaching directories. Numbers group
related entries; the route below gives prerequisites across directories.
All supplied short demonstrations run in the locked CPU environment without
Gym, external downloads or a GPU. Shared modules are organized by responsibility
under [`dl_utils/`](dl_utils/README.md), independently of the lesson numbering.

| Teaching directory | Entries | Contents |
|---|---:|---|
| [1.0 tabular foundations](reinforcement_learning/1.0_tabular_foundations/) | 8 | A stationary bandit, dynamic programming, MC and one-step TD control |
| [2.0 multistep and approximation](reinforcement_learning/2.0_multistep_and_approximation/) | 8 | Multistep returns, traces, linear TD and retained batch/off-policy extensions |
| [3.0 deep control](reinforcement_learning/3.0_deep_control/) | 8 | DQN/DDQN, policy gradients, PPO, optional SAC, then retained value/goal/cooperative extensions |
| [4.0 imitation and offline learning](reinforcement_learning/4.0_imitation_and_offline/) | 5 | Same-log BC/IQL first; separate expert BC/GAIL extensions |
| [5.0 generative policies](reinforcement_learning/5.0_generative_policies/) | 5 | A2 Diffusion Policy and the retained FQL extension |
| [6.0 models and planning](reinforcement_learning/6.0_models_and_planning/) | 9 | Dyna, optional small-board search, retained single-agent search, and A1 model-based examples |

### Main route

Use `7.2a-rl-basics.md` for task, return and ending definitions, and
`7.5-rl-data-and-evaluation.md` alongside each experiment. Theory reading,
implemented coverage and actual training evidence are separate: a complete
theory discussion does not require a new script or training run for every variant.

| Learning step | Existing entry | Current theory |
|---|---|---|
| Estimation and exploration | [1.0 bandit comparison](reinforcement_learning/1.0_tabular_foundations/1.0_bandit_comparison.py) | `7.2b-bandits.md` |
| Bellman evaluation and improvement | [2.0 dynamic programming](reinforcement_learning/1.0_tabular_foundations/2.0_dynamic_programming.py) | `7.2c-bellman-dp.md` |
| Complete returns, bootstrapping and control | [Tabular entries 3.0–3.1 and 4.0–4.2](reinforcement_learning/1.0_tabular_foundations/) | `7.2d-mc-td.md` |
| Real and learned-model experience | [1.0 Dyna-Q](reinforcement_learning/6.0_models_and_planning/1.0_dyna_q.py), after tabular Q-learning | `7.2d-mc-td.md`, section 6; no neural world-model prerequisite |
| Multistep returns and eligibility traces | [Entries 1.0–1.3](reinforcement_learning/2.0_multistep_and_approximation/), including TD(lambda) and Sarsa(lambda) | `7.2e-multistep.md`; Watkins is a retained extension in the same comparison |
| Approximation and failure conditions | [2.0 linear TD/projection](reinforcement_learning/2.0_multistep_and_approximation/2.0_linear_td_projection.py), [2.1 Baird counterexample](reinforcement_learning/2.0_multistep_and_approximation/2.1_baird_counterexample.py) | `7.2f-value-learning.md` |
| Neural value learning | [1.0 DQN/DDQN](reinforcement_learning/3.0_deep_control/1.0_dqn.py) | `7.3a-dqn-double-dqn.md` |
| Policy gradients and a bootstrap critic | [2.0 REINFORCE, baseline and AC](reinforcement_learning/3.0_deep_control/2.0_policy_gradient.py) | `7.3b-policy-gradient.md` |
| Frozen advantages and policy updates | [3.0 GAE/PPO](reinforcement_learning/3.0_deep_control/3.0_ppo.py) | `7.3c-ppo.md` |

The value and policy branches share classical foundations; neither DQN nor
continuous control is a prerequisite for policy gradients/PPO. The historical
`a2c` result key denotes single-environment, one-step advantage actor-critic;
it does not claim the synchronous multistep A2C flow described in 7.3b.

The bandit lesson keeps its four algorithms and experiment loop in one script.
It uses a fixed, stationary 10-arm Bernoulli task with independent 0/1 rewards
and no context. Edit `EPSILONS`, `UCB_COEFFICIENTS`, `THOMPSON_PRIORS`, and
`GRADIENT_STEP_SIZES` at the top to compare parameter settings within each
algorithm. UCB uses `Q + c * sqrt(log(t + 1) / N)` after sampling every arm once;
`c=sqrt(2)` gives the UCB1 bonus. Gradient bandit uses a historical-mean baseline,
updating preferences before incorporating the current reward into the baseline.

Each algorithm saves an average-reward plot and an optimal-action-percentage
plot, for eight PNGs in total. At each step, reward and optimal-action indicators
are averaged across independent runs; the latter is multiplied by 100. These
are learning curves that include exploration, with each line showing one
parameter setting. The experiment uses a fixed seed and separate local action
and reward generators per run. Nonstationary/contextual tasks, frozen-policy
evaluation, and additional experiment archives are outside this simple lesson.

PPO compares clipped and unclipped probability-ratio surrogates under the same
initialization, GAE settings and interaction/optimization budgets. Each variant
collects its own fresh rollouts, then freezes old log probabilities, advantages
and value targets throughout the minibatch epochs. Final greedy evaluation
reports both undiscounted returns and returns discounted with the training gamma;
neither is the collected-reward training curve. These small comparisons do not
establish a general ranking or replace task-specific hyperparameter studies.

### Three optional routes

`(Optional)` corresponds to the theory guide's `（选学）` marker. Choose each
route by its own prerequisites; completing all three is not a common requirement.

| Route | Entry and prerequisite | Current theory |
|---|---|---|
| SAC (Optional) | [4.0 continuous control](reinforcement_learning/3.0_deep_control/4.0_continuous_control.py); stochastic AC, TD and bounded-action densities | `7.4a-sac.md`; defaults to SAC, without requiring DDPG/TD3 |
| Same-log BC/IQL (Optional) | [1.0 prepare mixed data](reinforcement_learning/4.0_imitation_and_offline/1.0_prepare_dataset.py) → [1.1 comparison](reinforcement_learning/4.0_imitation_and_offline/1.1_offline_comparison.py); use the existing prepared log when available | `7.4b-imitation-and-offline-rl.md`; identical data/splits/transforms and evaluation protocol |
| Small-board MCTS/AlphaZero (Optional) | [2.0 AlphaZero](reinforcement_learning/6.0_models_and_planning/2.0_alphazero.py); known rules, Bellman reasoning and neural classification/regression | `7.4c-search-and-self-play.md`; pure MCTS, network-only and network-guided search under declared budgets |

Configure the entry's constants, then run from the repository root:

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_tabular_foundations/1.0_bandit_comparison.py
uv run --locked --no-sync python reinforcement_learning/3.0_deep_control/1.0_dqn.py
uv run --locked --no-sync python reinforcement_learning/3.0_deep_control/2.0_policy_gradient.py
uv run --locked --no-sync python reinforcement_learning/3.0_deep_control/3.0_ppo.py
uv run --locked --no-sync python reinforcement_learning/4.0_imitation_and_offline/1.1_offline_comparison.py
uv run --locked --no-sync python reinforcement_learning/6.0_models_and_planning/2.0_alphazero.py
```

DQN defaults to DQN/DDQN, continuous control to SAC, and the fixed-log comparison
to BC/IQL. The original Dueling/PER, DDPG/TD3 and CQL/offline-SAC branches remain
available through each entry's explicit extension configuration. BC on a separate
expert log is a different experiment from the same-log BC/IQL comparison.

### A1/A2 routes and retained extensions

Specialized theory now lives outside the general RL route. Existing code stays
in its current topic directory; moving theory does not create a new training task.

| Direction | Existing code | Current reference under `reading-guide/` |
|---|---|---|
| Dynamics learning and MPC/CEM | [3.0 PETS](reinforcement_learning/6.0_models_and_planning/3.0_pets.py), with [4.0 MBPO](reinforcement_learning/6.0_models_and_planning/4.0_mbpo.py) as a model-for-learning extension | `A1-world-models/A1.0a-model-learning-and-planning.md`; model fitting, planning and their different uses |
| Latent imagination and behavior | [5.0 DreamerV3](reinforcement_learning/6.0_models_and_planning/5.0_dreamerv3.py) | `A1-world-models/A1.0b-latent-world-models-and-dreamerv3.md` |
| Action-chunk behavior cloning | [0.0 prepare demonstrations](reinforcement_learning/5.0_generative_policies/0.0_prepare_demonstrations.py) → [1.0 Diffusion Policy](reinforcement_learning/5.0_generative_policies/1.0_diffusion_policy.py) → [1.1 evaluation](reinforcement_learning/5.0_generative_policies/1.1_evaluate_diffusion_policy.py) | `A2-spatial-and-embodied-intelligence/A2.0a-diffusion-policy.md`; no IQL prerequisite |

Retained extensions include off-policy MC/control and traces,
batch value learning, Dyna-Q+/prioritized sweeping, single-agent rollout/MCTS,
QR-DQN/DRQN, DDPG/TD3/HER, expert BC/GAIL, CQL/offline SAC, FQL and cooperative
value decomposition. The deep-control extensions follow the main/optional
entries at 5.x–7.x; expert BC/GAIL occupy 2.x in the imitation/offline directory.
Single-agent rollout/MCTS at 2.1–2.2 in models/planning use discounted MDP returns,
distinct from the zero-sum player-perspective search inside 2.0 AlphaZero.

These methods are maintained examples, not an implementation backlog. Methods
only located in the new 7.1 map do not become pending additions. Where a full
tutorial was removed, source comments distinguish the current map location from
the pinned historical derivation at `ai-notebooks@16ff2bc`; historical references
are not presented as files in the current guide.

Classical entries configure experiments and call the algorithms in
[`dl_utils/classical_rl/`](dl_utils/classical_rl/).
Reinforcement-learning outputs are grouped by algorithm family under
`output/rl/<category>/<experiment>/`. Fresh runs reset their result directory
and write files directly to it. Method and seed folders organize the individual
runs within an experiment. Training and evaluation show `tqdm` progress in units
such as runs, episodes, environment steps, or optimizer updates.
An explicit resume preserves the result directory when it contains an input
checkpoint. The diffusion policy and FQL evaluators accept fixed training
directories and earlier timestamped runs. Dataset preparation reuses frozen data
under `data/reinforcement_learning/`.
Recovery claims apply only to the declared saved boundaries. Short CPU runs,
including weak results, are teaching evidence rather than paper-scale reproductions.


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
- [Mathematical Foundations of Reinforcement Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning) —
  Shiyu Zhao.
- [Reinforcement Learning: An Introduction (2nd ed.)](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) —
  Richard S. Sutton and Andrew G. Barto.
- [Hands-On Modern RL](https://github.com/walkinglabs/hands-on-modern-rl) —
  WalkingLabs.
