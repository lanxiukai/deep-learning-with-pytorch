# `dl_utils`

`dl_utils` is the internal utility package shared by this repository's
PyTorch and reinforcement-learning lessons. It provides reusable data, model,
runtime, checkpoint, and plotting primitives; lesson scripts remain the
authoritative place for training loops, experiment budgets, and model-specific
objectives.

## Environment

This package is installed in editable mode by the repository's
[locked project setup](../README.md#quick-start). It does not own a separate
environment or dependency workflow.

## Package map

| Area | Responsibility | Start with |
|---|---|---|
| [d2l/](d2l/) | D2L-style textbook helpers | The relevant lesson call site |
| [data/](data/) | Downloads, datasets, image preparation, and loaders | [datasets/](data/datasets/) and [vision.py](data/vision.py) |
| [diffusion/](diffusion/), [ebm/](ebm/), [gan/](gan/), [vae/](vae/) | Model-family building blocks | The importing lesson and focused source module |
| [inference/](inference/) | Model-independent batched inference and fixed class-latent grids | [batching.py](inference/batching.py) and [latent_sampling.py](inference/latent_sampling.py) |
| [evaluation/](evaluation/) | Supervised evaluation, image features, distribution metrics, and reconstruction metrics | [supervised.py](evaluation/supervised.py), [image_features.py](evaluation/image_features.py), [distribution_metrics.py](evaluation/distribution_metrics.py), and [reconstruction_metrics.py](evaluation/reconstruction_metrics.py) |
| [classical_rl/](classical_rl/) | NumPy tabular tasks, policy/return primitives, batch equations and classical planning/search | [tabular.py](classical_rl/tabular.py), [tabular_updates.py](classical_rl/tabular_updates.py), [off_policy.py](classical_rl/off_policy.py), and [planning.py](classical_rl/planning.py) |
| [deep_rl/](deep_rl/) | Neural control, recurrent/goal/cooperative tasks and replay, local targets and boundary recovery | [environments.py](deep_rl/environments.py), [networks.py](deep_rl/networks.py), [recurrent.py](deep_rl/recurrent.py), [goal_replay.py](deep_rl/goal_replay.py), and [cooperative.py](deep_rl/cooperative.py) |
| [policy_learning/](policy_learning/) | Demonstrations and fixed logs, imitation/offline objectives, normalized policies and diffusion/flow policy components | [datasets.py](policy_learning/datasets.py), [imitation.py](policy_learning/imitation.py), [offline_losses.py](policy_learning/offline_losses.py), [generative_networks.py](policy_learning/generative_networks.py), and [sampling.py](policy_learning/sampling.py) |
| [model_based_rl/](model_based_rl/) | Probabilistic models/MPC, synthetic replay, Dreamer and known-rule self-play components | [ensemble.py](model_based_rl/ensemble.py), [planning.py](model_based_rl/planning.py), [dreamer_model.py](model_based_rl/dreamer_model.py), [game_search.py](model_based_rl/game_search.py), and [self_play.py](model_based_rl/self_play.py) |
| [runtime/](runtime/), [training/](training/) | Devices, precision, checkpoints, metrics, and optimization | [precision.py](training/precision.py), [checkpoints.py](training/checkpoints.py), [metrics.py](training/metrics.py), and [history.py](training/history.py) |
| [filesystem/](filesystem/), [plot/](plot/) | Project paths, output directories, and figures | [figures.py](plot/figures.py), [curves.py](plot/curves.py), and [images.py](plot/images.py) |

## Design boundaries

- Core RL code includes both the problem models and the algorithms that solve
  them. A problem model defines states, actions, transitions, rewards, and
  termination. Experiment support handles seed setup, progress, output paths,
  persistence, and plotting.

- The four RL theme packages remain flat. The
  [lesson navigation](../README.md#reinforcement-learning) separately organizes
  six teaching topics and the `ai-notebooks@a9023af` theory scope: classical
  small experiments, DQN/DDQN, policy gradients/AC and GAE/PPO, with independent
  SAC, same-log BC/IQL and small-board search/self-play options. Model learning,
  MPC/CEM and Dreamer refer to A1; Diffusion Policy refers to A2. There is no
  umbrella `rl/` package or production import of a numbered lesson. Existing
  extensions remain supported without turning map-only methods into pending
  implementation tasks. Removed tutorials are identified as pinned historical
  references in the relevant source comments.

- [classical_rl/](classical_rl/) contains the NumPy problem models and algorithms
  behind the classical lessons. [tabular.py](classical_rl/tabular.py) defines
  the shared finite MDPs. [dynamic_programming.py](classical_rl/dynamic_programming.py)
  implements policy evaluation, including the linear solve, and truncated
  policy iteration. [bandits.py](classical_rl/bandits.py),
  [monte_carlo.py](classical_rl/monte_carlo.py) and
  [temporal_difference.py](classical_rl/temporal_difference.py) cover the tabular
  foundations. [maximization_bias.py](classical_rl/maximization_bias.py) compares
  Q-learning and Double Q-learning. [multistep.py](classical_rl/multistep.py)
  contains on-policy n-step methods, and [off_policy.py](classical_rl/off_policy.py)
  contains the off-policy targets and fixed-target prediction experiment.
  [eligibility_traces.py](classical_rl/eligibility_traces.py) implements trace
  methods. [tabular_updates.py](classical_rl/tabular_updates.py) shares action
  selection, return targets, and trace updates across these learners.
  [value_approximation.py](classical_rl/value_approximation.py) covers online
  linear TD. [batch_value_learning.py](classical_rl/batch_value_learning.py)
  groups LSTD, LSPI, and fitted Q iteration. [dyna.py](classical_rl/dyna.py) and
  [search.py](classical_rl/search.py) return per-run data for planning and
  single-agent search. [model_based_rl/game_search.py](model_based_rl/game_search.py)
  contains known-rule zero-sum search. The numbered lessons supply task settings,
  show progress and save the returned data and figures using the reporting and
  plotting helpers. [experiment_support.py](classical_rl/experiment_support.py)
  builds independent NumPy streams and writes Dyna run archives.

- [deep_rl/](deep_rl/) supplies the scalar, quantile and recurrent value
  primitives alongside bounded policies and targets. Its
  [environments.py](deep_rl/environments.py) also owns the shared delayed-cue
  task used by DRQN and Dreamer. Goal relabeling stays explicit in
  [goal_replay.py](deep_rl/goal_replay.py), with reward/ending definitions in
  [goal_env.py](deep_rl/goal_env.py). Cooperative utilities and target selection
  are grouped in [cooperative.py](deep_rl/cooperative.py); the
  [joint replay](deep_rl/joint_replay.py) and
  [cooperative task](deep_rl/cooperative_env.py) preserve synchronized data and
  local-only execution. Transition, recurrent, goal and joint replay retain
  their different semantics. [evaluation.py](deep_rl/evaluation.py) shares
  frozen original-goal and paired-cue evaluation, with task settings and seeds
  supplied by the entries. [goal_records.py](deep_rl/goal_records.py) saves and
  plots the computed goal evaluation results.
  [discrete_training.py](deep_rl/discrete_training.py),
  [policy_gradient.py](deep_rl/policy_gradient.py),
  [continuous_training.py](deep_rl/continuous_training.py), and
  [cooperative_training.py](deep_rl/cooperative_training.py) implement the
  collection and optimizer updates between the lessons' checkpoint boundaries.

- [policy_learning/](policy_learning/) groups reusable data and policy
  components for imitation, offline and generative lessons. Whole-trajectory
  splitting and training-only normalization live in
  [datasets.py](policy_learning/datasets.py). [dataset_io.py](policy_learning/dataset_io.py)
  reads and writes frozen datasets. [demonstrations.py](policy_learning/demonstrations.py)
  defines obstacle demonstrations and causal action windows.
  [normalized_policies.py](policy_learning/normalized_policies.py) retains the
  bounded, state-dependent Gaussian policies used by offline methods, while
  [generative_networks.py](policy_learning/generative_networks.py) retains the
  distinct Gaussian BC, temporal U-Net and flow/student parameterizations.
  [checkpointing.py](policy_learning/checkpointing.py) restores the trained policies.
  Optimizer ordering lives in [imitation_training.py](policy_learning/imitation_training.py),
  [offline_training.py](policy_learning/offline_training.py), and
  [generative_training.py](policy_learning/generative_training.py).

- [model_based_rl/](model_based_rl/) keeps PETS/MBPO and Dreamer-specific
  distributions, losses, replay and optimization contracts explicit. Game rules
  are isolated in [game_rules.py](model_based_rl/game_rules.py); policy/value
  prediction and completed-game replay are in
  [self_play.py](model_based_rl/self_play.py). Keeping these components in one
  package does not equate learned-dynamics control with known-rule self-play.
  [mbpo.py](model_based_rl/mbpo.py) updates synthetic replay.
  [mbpo_records.py](model_based_rl/mbpo_records.py) packages transition logs,
  checkpoint extras and reports. Numerical collection, learning and planning
  live in [alphazero.py](model_based_rl/alphazero.py),
  [pets_training.py](model_based_rl/pets_training.py),
  [mbpo_training.py](model_based_rl/mbpo_training.py), and
  [dreamer_training.py](model_based_rl/dreamer_training.py).

- [training/experiment_reporting.py](training/experiment_reporting.py) prepares
  fixed result directories and saves configuration, source snapshots, raw arrays,
  per-run summaries, and plots. Fresh runs reset their own output directory.
  Entries declare inputs that need to be preserved for a resume. The existing
  [training/checkpoints.py](training/checkpoints.py) provides checkpoint I/O;
  algorithm-specific adapters retain replay, RNG and recovery boundaries.
  Numbered RL entries select task settings, schedule evaluation and recovery,
  and write the data returned by the algorithm modules.

- Small probability, random-stream and focused loss helpers may be shorter
  than a typical module because their contracts are narrow and reusable.
  Short dataset preparation entries remain separate to make data creation an
  explicit prerequisite. Complex integrated algorithms may remain longer when
  their model, behavior and recovery boundaries need to be read together.

- [data/datasets/](data/datasets/) owns dataset readers, labels, preparation
  rules, and the named download catalog. CelebA separates image/attribute
  reading, CPU/CUDA pipelines, and local split preparation. Glasses keeps its
  reviewed correction JSON beside the dataset module and includes it in the
  built package.
  [data/downloads.py](data/downloads.py) owns HTTP/Kaggle downloads and archive
  extraction; [data/preparation.py](data/preparation.py) builds image caches;
  [data/loading.py](data/loading.py) owns loader construction and tensor batches.
  Dataset wrappers retain their shuffle, drop-last, pinning, and worker-sharing
  policies. [data/vision.py](data/vision.py) retains ImageFolder helpers and the
  original D2L/EBM loader imports.

- [runtime/devices.py](runtime/devices.py) owns device selection and explicit
  CUDA backend configuration. [runtime/randomness.py](runtime/randomness.py)
  owns seeding and RNG snapshots; [runtime/timing.py](runtime/timing.py) owns
  the general-purpose timer. Training precision and backward-step policies
  remain in [training/precision.py](training/precision.py), and optimizer
  construction belongs to [training/optimization.py](training/optimization.py).
  Checkpoints retain their existing RNG payload and restoration semantics.
  `training.timing.Timer` remains available for D2L and EBM callers;
  [filesystem](filesystem/__init__.py) exports its two path/directory helpers.

- [training/metrics.py](training/metrics.py) owns scalar accumulators;
  [evaluation/supervised.py](evaluation/supervised.py) owns dataset-level
  accuracy and loss evaluation. [training/history.py](training/history.py)
  aligns metric histories and writes CSV records without running models.
- [plot/curves.py](plot/curves.py) and [plot/images.py](plot/images.py) render
  prepared data, including numeric metric comparisons with caller-supplied axis
  limits. [training/artifacts.py](training/artifacts.py) owns `TrainingMetrics`,
  which tracks a separate observation count for each metric and writes history
  CSVs and panels. It also composes history records, inference, and plotting
  for training outputs, including
  conditional sample grids and optional metric curves. GAN-specific loss
  layouts and BF16 sample grids belong to [gan/artifacts.py](gan/artifacts.py).
  Existing D2L and EBM imports through `training.metrics` and `plot.figures`
  remain available; new callers use the focused modules above.

- The [foundation lessons](../visual_generation/3.0_diffusion_model/) cover
  DDPM/CFG, VP score with classifier guidance and linear CFM/RF. The sibling
  [modern lessons](../visual_generation/4.0_modern_visual_generation/) cover
  LDM, EDM, DiT, SiT/REPA, SR3/CDM, CD, iMF and DMD2. Both series use
  [diffusion/](diffusion/) and retain separate numbered training and evaluation
  entries.
  [afhq.py](data/datasets/afhq.py) owns the AFHQv2 download, extraction, splits
  and lossless 128px cache. [download_dataset.py](../tool_scripts/download_dataset.py)
  calls that complete pipeline; [data.py](diffusion/data.py) loads the prepared
  images using the shared manifest.
  Both series default to `data/afhqv2-128/`, with cat/dog/wild labels and
  12,904/1,432/1,467 training/validation/test images;
  [evaluation.py](diffusion/evaluation.py) supplies Clean-FID features,
  distribution metrics, held-out generation reports and super-resolution
  evaluation. [classifiers.py](diffusion/classifiers.py) owns the clean/noisy
  classifier definitions, reusable evaluator training and held-out classifier
  metrics. Callers supply their own model, data loaders, device, training
  hyperparameters, output paths, split, noise times and seed. The module has no
  standalone training entry or shared run configuration; evaluator weights may
  still be reused across generation lessons. The explicit caller
  [4.1_class_evaluator.py](../visual_generation/3.0_diffusion_model/4.1_class_evaluator.py)
  owns the shared clean evaluator training configuration for both series.
  Foundation lessons use script constants and direct training/sampling
  calls. Modern lessons follow the same approach: their entries expose codec,
  transformer, super-resolution and distillation objectives directly. Shared
  [checkpoint I/O](diffusion/checkpoints.py) takes an explicit model `kind`;
  foundation entries also pass `task` to preserve their nested algorithm and
  dataset metadata. The `unet` kind reconstructs one configurable
  `TimeConditionedUNet` for both unconditional and class-conditional models;
  EDM and consistency models store that same inner network configuration. Constructors
  are imported on demand, so shared data, classifier and evaluation imports do
  not load advanced models. [unet.py](diffusion/unet.py) keeps shared time
  embeddings and residual blocks beside `TimeConditionedUNet`. Its sections
  distinguish shared time conditioning, optional categories and CDM's extra condition-noise
  embedding, then show encoder/middle/decoder dataflow explicitly. The optional
  `SingleTokenClassConditioning` helper appears last in the file.
  [training.py](diffusion/training.py) wraps the generic epoch checkpoint helpers
  to restore named models, optimizers, RNG and histories after validating each
  lesson's full recipe. Training loops and optimizer updates remain in the
  entries. Modern inference exports require the current algorithm recipe and
  snapshot/dependency identities; evaluation reads their saved settings directly.
  Latent generators keep an exact local codec copy and validate it before decoding.
  Inference exports and complete recovery state use separate files.
  [sr3.py](diffusion/sr3.py) supplies the image condition and augmentation level
  through that shared U-Net interface. [ddpm.py](diffusion/ddpm.py)
  owns discrete schedules, Gaussian updates, CFG and DiT's learned variance; [kl_autoencoder.py](diffusion/kl_autoencoder.py) includes codec
  calibration and reconstruction evaluation;
  [edm.py](diffusion/edm.py) groups EDM preconditioning, sigma-space solvers,
  consistency distillation and DMD2 helpers.
  [flow_matching.py](diffusion/flow_matching.py) groups CFM/SiT integration and
  iMF without merging their algorithm definitions. Both series share the RGB distribution metrics and data.
  SiT exposes actual-time sampling density and SDE settings. iMF exposes true
  boundary reuse, an optional supervised velocity head, adaptive weighting and
  guidance, plus token/adaLN controls. The shared Transformer also supports
  optional two-dimensional RoPE and Q/K normalization. SR condition ablations
  and class/augmentation controls are selected by callers and stored in recipes.
  Generation evaluation records per-image forward counts, sampling-only timing,
  conditional class metrics and protocol metadata; prior completed runs are
  archived. Cascade evaluation compares the actual observation and only reports
  paired reconstruction metrics when a valid aligned target exists.
  Diffusion time-bin aggregation, schedule plots, noisy-classifier panels and
  evaluation axis-limit policy stay in [reporting.py](diffusion/reporting.py).
  Generic recorders and numeric plot renderers live in `training/artifacts.py`
  and `plot/curves.py`; these public modules do not import diffusion code.
  The metric protocol remains distinct from existing GAN/VAE protocols.
- GANs use one module per algorithm. [progan.py](gan/progan.py),
  [stylegan.py](gan/stylegan.py), and [stylegan2.py](gan/stylegan2.py) keep their
  model definitions and continuation adapters together; StyleGAN2 also keeps
  its fixed-resolution options, epoch schedules, and path-length penalty there.
  Existing model imports such as `from dl_utils.gan.progan import ProGANGenerator`
  retain their meaning. Lesson scripts still own experiment budgets,
  objectives, regularization timing, and update order.
- [gan/training.py](gan/training.py) groups shared GAN objectives and update
  steps, progressive schedules, conditional hinge epochs, EMA buffer calibration,
  latent mixing, and R1. It also owns CelebA run setup, model/EMA initialization,
  checkpoint restoration, and kimg histories. It depends on shared utilities,
  without importing concrete GAN model modules.
- [gan/continuation.py](gan/continuation.py) owns bounded continuation,
  checkpoint recovery, the CelebA generator evaluation protocol, and candidate
  selection. Each algorithm module supplies explicit constructors, configuration,
  checkpoint compatibility, sampling settings, and a callback to the lesson
  trainer. Existing `--refine-*` flags and checkpoint keys, including StyleGAN2's
  historical `path_mean` field, retain their meaning.
- [gan/stylegan_layers.py](gan/stylegan_layers.py) shares numerical layers;
  [gan/artifacts.py](gan/artifacts.py) renders GAN loss layouts and fixed-latent
  sample grids. These, `training.py`, and `continuation.py` are the four shared
  support modules alongside the algorithm files.
- [inference/](inference/) shares bounded tensor inference and paired
  class-latent grids across GANs, VAEs, and plotting helpers without depending
  on a model family.
- [data/datasets/celeba/](data/datasets/celeba/) loads aligned faces using the official
  partitions and optional binary attributes. Conditional GANs use Smiling
  labels with 64x64 images.
- [vae/vae.py](vae/vae.py) implements the 256x256 introductory VAE and the
  comparable standard/beta-VAE training path using the RGB encoder/decoder in
  [vae/vae_common.py](vae/vae_common.py). Focused modules cover 256x256 RGB
  hierarchical VAEs on glasses-256 plus reusable discrete-tokenizer, token-prior,
  and perceptual-autoencoder blocks for the 256x256 glasses-256 lessons.
- [diffusion/kl_autoencoder.py](diffusion/kl_autoencoder.py) independently owns
  the KL codec, learned LPIPS wrapper, and reconstruction PatchGAN. Its f=8
  configuration maps 256px RGB to 4x32x32 latents. The codec's posterior scale
  is calibrated on training images and frozen for LDM, DiT, SiT and iMF;
  diffusion lessons do not import the GAN or VAE model-family packages.
- [vae/discrete_workflow.py](vae/discrete_workflow.py) provides small helpers for
  glasses-256 loading, fixed preview images, one-time in-memory token encoding,
  ordinary epoch checkpoints, basic loss curves, and final model pairs.
  The VQ-VAE/FSQ/VQGAN lessons own the stage order and tokenizer epoch loops.
  Read each lesson's `train()` first: load images, train the tokenizer, freeze
  and encode, train the prior, then save the pair. There is no model selection,
  monitoring subset, disk token cache, or stage state machine.
  [vae/pixelcnn.py](vae/pixelcnn.py) owns the PixelCNN model and raster sampler.
  [vae/pixelcnn_training.py](vae/pixelcnn_training.py) shares prior setup,
  epoch loops, and recovery for VQ-VAE and FSQ. Training depends on the workflow
  helpers and model; paired-model loading depends only on the model, keeping
  these module dependencies acyclic.
  Their tokenizer losses stay explicit in the lesson scripts; VQGAN also keeps
  its own Transformer training loop.
  Each stage keeps a short loss history and writes one loss figure. Eight-image
  previews run on the first epoch, every ten epochs, and the final epoch.
  `tokenizer_latest.pth` and `prior_latest.pth` provide same-recipe epoch recovery;
  the latter includes the frozen tokenizer alongside the prior. A final
  `model.pth` stores both model configurations and both sets of weights together.
  The 6.2/7.1 evaluations load that pair and save reconstruction and sample grids.
  VQ models return reconstruction, token indices, and commitment loss; FSQ
  returns reconstruction and token indices. Quantizers return quantized latents
  instead of reconstructions. Tokenizer modules do not import the workflow.
  PixelCNN uses one stream of A/B masked convolutions
  with ordinary bottleneck residual blocks. The lessons use a grouped 63x63
  first mask and 15 residual blocks for their 32x32 grids. Only this selected
  PixelCNN architecture is retained; there is no legacy architecture selector.
  Sampling recomputes full-grid logits for each position.
  [vae/causal_transformer.py](vae/causal_transformer.py) owns the Transformer
  prior, its samplers, input embeddings, pre-norm causal blocks, multi-head
  attention, GELU feedforward modules, and caller-owned KV caches. Feedforward
  layers form an explicit Linear/GELU/Dropout/Linear sequence. Parallel training and incremental
  decoding share one forward path: embeddings, causal blocks, final normalization,
  and the tied output projection. Each layer's cache preallocates
  K/V tensors in their projected dtype, appends one position at a time, and
  reorders beam parents.
  Its complete image-token embedding matrix is shared with the output projection;
  `CausalInputEmbedding` owns that matrix, the separate input-only BOS vector,
  and learned positions with an offset for cached decoding.
  Its layers are independently initialized.
  Both samplers temporarily disable dropout and restore the previous mode.
  Transformer training stays parallel; caches last for one sampling call and
  are never saved in checkpoints. The prior supports multinomial, greedy,
  top-k, and top-p decoding, plus beam search that reorders cached prefixes.
  Sampling temperature affects only stochastic output-token selection, which is
  separate from the decoding loop. Generation options are validated in the VQGAN
  entry scripts; internal caches assume consecutive single-token inference.
  The VQGAN recipe records the sequential-FFN architecture for same-recipe epoch
  recovery. Earlier prior checkpoints require retraining; there is no legacy
  weight conversion.
  [vae/tokenizers.py](vae/tokenizers.py) supplies the shared
  quantizers and VQ-VAE/FSQ image tokenizers.
  VQ-VAE/FSQ use three downsampling steps: 256x256 images map to 32x32 grids
  with 128/240 possible codes. VQGAN uses `TOKENIZER_DOWNSAMPLE_STEPS=4` for
  16x16 grids with 512 possible codes. VQ-VAE/FSQ ignore folder labels; VQGAN's prior
  uses G=0 and NoG=1. Final-pair loading checks image size, vocabulary, token
  grid, and class names. VQGAN retains its own backbone, objective, and budget.
- [vae/conditional_vae.py](vae/conditional_vae.py) owns the 256x256 glasses
  CVAE, conditional objective, cache metadata contract, and evaluation figures.
  Its RGB backbone is shared with standard VAE, beta-VAE, and HVAE/Ladder through
  [vae/vae_common.py](vae/vae_common.py); all use the existing glasses-256 cache.
  Its lesson entries reuse [data/loading.py](data/loading.py) and the shared
  model-weight checkpoint helpers. Sampling reuses the fixed class-noise grid
  and bounded inference in [inference/](inference/), Gaussian
  reparameterization in [vae/vae_common.py](vae/vae_common.py), and labeled
  grids in [plot/images.py](plot/images.py). The scripts retain optimization
  order, hyperparameters, and artifact timing.
- [training/checkpoints.py](training/checkpoints.py) owns serialization and
  state restoration; [training/session.py](training/session.py) manages output
  lifecycles without owning optimization loops.
- [training/ema.py](training/ema.py) shares parameter averaging across model
  families; [training/validation.py](training/validation.py) checks finite
  model, optimizer, and auxiliary state. Worker-count resolution belongs to
  [data/loading.py](data/loading.py).

## API and side effects

- Source files are canonical. Module docstrings explain purpose, and `__all__`
  identifies explicitly exported names; unprefixed names without it may still
  be lesson-facing helpers.
- Downloads, directory resets, artifact writes, and random-seed operations
  have external effects. Keep them explicit in a lesson or script.
- GAN artifacts default to `output/gan/` unless `DL_OUTPUT_ROOT` is set.
- Update this README only when the package map or cross-module design
  boundaries change; imports and symbol inventories belong to source and type
  checking.
