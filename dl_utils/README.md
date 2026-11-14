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
| [classical_rl/](classical_rl/) | Classical tasks, traces/multistep targets, batch value primitives, planning/search state, random streams, and records | [tabular.py](classical_rl/tabular.py), [bandits.py](classical_rl/bandits.py), [returns.py](classical_rl/returns.py), [planning.py](classical_rl/planning.py), [search.py](classical_rl/search.py), and [reporting.py](classical_rl/reporting.py) |
| [deep_rl/](deep_rl/) | Control environments, transition/sequence replay, scalar/quantile/recurrent Q, policies, local targets and boundary recovery | [environments.py](deep_rl/environments.py), [networks.py](deep_rl/networks.py), [replay.py](deep_rl/replay.py), [targets.py](deep_rl/targets.py), and [checkpointing.py](deep_rl/checkpointing.py) |
| [imitation_learning/](imitation_learning/) | Expert-positive GAIL discriminator/reward primitives | [discriminator.py](imitation_learning/discriminator.py) |
| [offline_rl/](offline_rl/) | Immutable trajectory datasets, self-contained normalized policies, expectile/AWBC/CQL terms | [datasets.py](offline_rl/datasets.py), [policies.py](offline_rl/policies.py), and [losses.py](offline_rl/losses.py) |
| [model_based_rl/](model_based_rl/) | Probabilistic ensemble/CEM, model-pool storage and Dreamer RSSM/loss/recovery primitives | [ensemble.py](model_based_rl/ensemble.py), [planning.py](model_based_rl/planning.py), [mbpo.py](model_based_rl/mbpo.py), and [dreamer_model.py](model_based_rl/dreamer_model.py) |
| [goal_conditioned_rl/](goal_conditioned_rl/) | Sparse goal task and immutable episode/future-goal replay | [environments.py](goal_conditioned_rl/environments.py), [replay.py](goal_conditioned_rl/replay.py) |
| [generative_policies/](generative_policies/) | Causal demonstration windows, temporal U-Net/flow/student networks and policy generation/evaluation | [data.py](generative_policies/data.py), [networks.py](generative_policies/networks.py), [sampling.py](generative_policies/sampling.py), and [evaluation.py](generative_policies/evaluation.py) |
| [search_self_play/](search_self_play/) | Fully observed game rules, policy/value networks and player-perspective tree statistics | The [AlphaZero entry](../reinforcement_learning/8.0_search_and_self_play/1.0_alphazero.py) |
| [multi_agent/](multi_agent/) | Cooperative tasks, aligned joint replay, local utilities and monotonic mixing | The [value-decomposition entry](../reinforcement_learning/9.0_cooperative_multi_agent/1.0_value_decomposition.py) |
| [runtime/](runtime/), [training/](training/) | Devices, precision, checkpoints, metrics, and optimization | [precision.py](training/precision.py), [checkpoints.py](training/checkpoints.py), [metrics.py](training/metrics.py), and [history.py](training/history.py) |
| [filesystem/](filesystem/), [plot/](plot/) | Project paths, output directories, and figures | [figures.py](plot/figures.py), [curves.py](plot/curves.py), and [images.py](plot/images.py) |

## Design boundaries

- The RL package map describes reusable responsibilities. The
  [code-side reading navigation](../README.md#reinforcement-learning) maps
  `ai-notebooks@16ff2bc` theory numbers and `(Optional)` markers to retained
  lessons. A shared primitive or a required theory section does not imply a
  complete implemented algorithm. TQC, DrQ-v2, MPO, Cal-QL, Decision Transformer,
  RND, Option-Critic, TD-MPC2, MuZero and MAPPO are recorded implementation
  candidates; the existing packages retain their declared algorithms.
  Available bounded-Gaussian utilities keep their entry-specific uses. The SAC
  UTD/modern-stability bridge still adds no REDQ, CrossQ or Scaling CrossQ code.

- The RL themes stay flat, without an umbrella package or numbered
  script imports. [deep_rl](deep_rl/) supplies common environment, shape,
  distribution, replay, gradient-boundary and recovery primitives. Its checkpoint
  adapter reuses [training/checkpoints.py](training/checkpoints.py), and ordinary
  recorders reuse [classical_rl/reporting.py](classical_rl/reporting.py).
  Numbered entries retain collection, targets, losses, update ordering, counters,
  resumption and evaluation; there is no generic algorithm Trainer.

  [offline_rl/datasets.py](offline_rl/datasets.py) owns whole-trajectory splits,
  training-only normalization and immutable source data shared by IQL/CQL/FQL.
  [offline_rl/policies.py](offline_rl/policies.py) stores transforms inside loaded
  actors. [imitation_learning](imitation_learning/) uses the same expert data for
  BC/GAIL and the core PPO primitives. [goal_conditioned_rl](goal_conditioned_rl/)
  adds valid same-episode goal labels while reusing the full TD3 components.

  [model_based_rl](model_based_rl/) reuses the core continuous environment for
  PETS; MBPO additionally uses SAC primitives. Dreamer has its own memory task,
  sequence replay, categorical RSSM,
  losses and optimizer/recovery conventions. [generative_policies](generative_policies/)
  independently implements action-block diffusion and full-flow/one-step FQL.
  Generative and Dreamer algorithms
  retain their own losses instead of substituting SAC/PPO losses.

  [deep_rl/distributional.py](deep_rl/distributional.py) supplies equal-mass
  quantile locations, mean-action targets and pairwise quantile-Huber loss.
  [deep_rl/recurrent.py](deep_rl/recurrent.py) supplies observation-only LSTM Q,
  whole-episode replay and separate observation/loss/bootstrap masks. Each
  recurrent network reconstructs its own state from saved reset history;
  lesson entries own collection and full-episode BPTT.

  [search_self_play](search_self_play/) keeps zero-sum player-perspective
  backups separate from the classical single-agent search helpers.
  [multi_agent](multi_agent/) separates local utility networks from the
  state-conditioned training mixer. Its action-selection API receives local
  observations and legal actions, without global state or a mixer.

- [classical_rl/](classical_rl/) supports the eight
  [classical lesson groups](../reinforcement_learning/1.0_classical_rl/).
  [tabular.py](classical_rl/tabular.py) owns finite transition/reward models,
  terminal masks, Random Walk/Gridworld/Cliff Walking, and exact policy-value
  solves. [policies.py](classical_rl/policies.py) owns epsilon-greedy action
  probabilities and exact-tie sampling; [bandits.py](classical_rl/bandits.py)
  contains bandit selection/update rules, including constant-step tracking.
  [returns.py](classical_rl/returns.py) constructs finite trajectory and
  importance-weighted targets; [tabular_updates.py](classical_rl/tabular_updates.py)
  handles local trace updates. [off_policy.py](classical_rl/off_policy.py)
  distinguishes sampled-bootstrap importance ratios from expected-residual
  trace targets. [least_squares.py](classical_rl/least_squares.py) constructs
  generally nonsymmetric sample moments and reports the effects of an explicit
  ridge; LSPI policy improvement and FQI label/refit loops stay in the lesson.
  [planning.py](classical_rl/planning.py) supplies
  deterministic learned models, predecessor bookkeeping, priority queues, and
  maze tasks; [search.py](classical_rl/search.py) supplies a finite search task,
  its exact oracle, and UCT statistics. These modules do not run experiments.

  [randomness.py](classical_rl/randomness.py) constructs caller-selected local
  streams. [evaluation.py](classical_rl/evaluation.py) and
  [artifacts.py](classical_rl/artifacts.py) retain the stationary bandit's
  metric/table/plot format. [reporting.py](classical_rl/reporting.py) creates
  unique caller-specified run directories and writes prepared raw arrays,
  per-run finals, mean/dispersion tables, figures, versions, and source copies
  for the other entries. The numbered scripts own configuration, budgets,
  interaction/algorithm loops, targets, aggregation, and save order. Helpers
  accept explicit inputs and paths, do not own whole learning runs, and never
  import numbered lesson scripts.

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
