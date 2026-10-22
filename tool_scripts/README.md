# Tool Scripts

This README is the operating index for repository-level tools: dataset
preparation, cloud GPU entry points, environment inspection, and standalone
visualizations. Dataset and cloud commands describe their options with `--help`.
The shared category evaluator lives in
[classifier_evaluation.py](../dl_utils/diffusion/classifier_evaluation.py).

## Running tools

Run commands from the repository root. Prepare the environment through the
[project quick start](../README.md#quick-start), then use these invocation
patterns:

```bash
uv run --locked --no-sync python tool_scripts/SCRIPT.py
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --help
```

`pytorch_test.py` is the read-only runtime check used by the quick start.

## Choose a task

| Goal | Start with | Main effect |
|---|---|---|
| Inspect the local PyTorch/CUDA runtime | `pytorch_test.py` | Read-only |
| Download or prepare a lesson dataset | `download_dataset.py` | Downloads data and may build derived caches |
| Train and validate the shared category evaluator | [Classifier evaluation module](../dl_utils/diffusion/classifier_evaluation.py) | Writes evaluator checkpoints and held-out classification reports |
| Create a local visualization | `sgd_animation.py` or `word_frequency.py` | Downloads data when needed and writes under `output/` |
| Prepare an existing cloud RTX 5080/5090 host | [Cloud GPU tools](cloud_gpu/README.md) | Installs host prerequisites and synchronizes selected project dependencies |

## GPU targets

The shared runtime check supports RTX 4070 Ti locally and RTX 5080/5090 on
cloud hosts. It reports the PyTorch/CUDA runtime, GPU model, and BF16 support:

```bash
uv run --locked --no-sync python tool_scripts/pytorch_test.py --gpu 4070ti
```

Cloud-specific setup and future cloud utilities belong in
[cloud_gpu/](cloud_gpu/README.md). Its guide covers environment installation,
optional dependencies, prepared datasets, short validation runs, training,
checkpoint recovery, and result transfer. Model-specific training and evaluation
remain in the numbered lesson directories; shared category evaluator tools live
in [classifier_evaluation.py](../dl_utils/diffusion/classifier_evaluation.py). The
[GAN roadmap](../visual_generation/1.0_generative_adversarial_network/0.0-ROADMAP.md)
describes direct refinement of the style-based GAN lessons.

## Safety boundaries

- Dataset and visualization commands can write under `data/` and `output/`.
- Cloud commands use an instance that already exists. They do not create, stop,
  or destroy provider resources, so billing remains your responsibility.

## Dataset profiles

Base dependencies cover torchvision datasets and the project's small download
registry. Run the downloader without arguments to prepare every dataset in its
documented order. This includes archive extraction and the required CelebA
splits, glasses cache, and AFHQv2 128px cache:

```bash
uv sync --extra examples --locked
uv run --locked --no-sync python tool_scripts/download_dataset.py
```

The default sequence is `mnist`, `fashion-mnist`, `house-prices`, `time-machine`,
`celeba`, `anime-face`, `glasses`, `airfoil`, `fra-eng`, `pokemon`, `afhqv2`.

Select one or several datasets by listing them after `--dataset`. Selections
run in the order given, and duplicates are ignored after their first
appearance:

```bash
uv sync --no-dev --extra celeba --locked
uv run --locked --no-sync python tool_scripts/download_dataset.py \
  --dataset mnist celeba glasses
```

SN-GAN, SAGAN, and BigGAN default to aligned CelebA under `data/celeba`,
using its official train and validation partitions, 64x64 faces, and Smiling
conditioning. VQ-VAE, FSQ, and VQGAN use 256x256 RGB images from
`data/glasses-256`. VQ-VAE and FSQ use unconditional token priors; VQGAN's
Transformer prior conditions on G=0 (with glasses) and NoG=1 (without glasses).
Their recorded training subsets provide diagnostics; the glasses cache has
no independent test split.

Explicit `--dataset all` is equivalent to omitting the option. The downloader
continues through the selected sequence after individual provider failures and
reports all failed datasets at the end. Selecting CelebA always prepares the
black/blond CycleGAN splits; selecting glasses always classifies, corrects, and
builds the 256-pixel cache.

### AFHQv2 for diffusion and modern generation

Download and preprocess the shared dataset once:

```bash
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset afhqv2
```

AFHQv2 follows the same complete pipeline when the downloader runs without
arguments, with `--dataset all`, or as part of a multi-dataset selection.
[afhq.py](../dl_utils/data/datasets/afhq.py) owns downloading, extraction,
split construction and image preprocessing; the script selects and calls it.

This downloads the [official AFHQv2 archive](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)
to `data/afhqv2/afhq_v2.zip`, extracts its 15,803 original 512x512 PNGs under
`data/afhqv2/images/<official-split>/<class>/`, and writes lossless 128x128 RGB
PNGs to the same relative paths under `data/afhqv2-128/images/`. Preparation
requires source short edges of at least 128 pixels, then uses bicubic short-edge
resizing and a center crop. Rerunning resumes an interrupted download, fills
missing original/cache images and verifies existing cache images. ZIP extraction
checks image CRCs; individual images and the completed cache manifest are
published atomically. The data follows the upstream CC BY-NC 4.0 license.

`data/afhqv2-128/diffusion_manifest.json` retains the official image IDs and
class mapping cat=0, dog=1, wild=2. The 1,467 official test images stay held out.
Split seed 42 reserves 10% of each official training class, rounded down, for
validation: 12,904 training and 1,432 validation images. All training and evaluation
entries in the [foundation](../visual_generation/3.0_diffusion_model/0.0-ROADMAP.md) and
[modern](../visual_generation/4.0_modern_visual_generation/0.0-ROADMAP.md) series default to
this prepared directory. They read cached 128x128 images directly and normalize
to `[-1,1]`; only training adds horizontal flips. SR conditions and upstream
64px generation use antialiased bicubic tensor downsampling of the same cache.
All classes and samples are retained; model conditioning modes are unchanged.

Rerun the same downloader command to reuse existing source images and fill
missing cache images. Only the prepared directory is needed on the training
host. Both lesson series use `DATA_DIR` in
[data.py](../dl_utils/diffusion/data.py). Programmatic preparation with custom
source/cache paths or worker counts remains available
through [prepare_afhqv2_cache](../dl_utils/data/datasets/afhq.py).

## Shared category evaluator

The shared [classifier evaluation module](../dl_utils/diffusion/classifier_evaluation.py)
trains one independent clean-image classifier for both generation series,
then checks its accuracy, per-class accuracy and confusion matrix on held-out
real images. Its checkpoint measures whether generated images match the
requested cat, dog, or wild category.

```bash
uv run --locked --no-sync python -m dl_utils.diffusion.classifier_evaluation
```

The default checkpoint is `output/diffusion/class_evaluator/latest.pth`.
Both evaluation series select it through their `CLASS_EVALUATOR` constant.
Edit `EPOCHS`, `LEARNING_RATE`, `OUTPUT_DIR` and `SPLIT` in the module.
Reports are written under `evaluation_<split>/` beside the checkpoint.
Importing the module exposes `train_evaluator()`, `evaluate_evaluator()` and
`classifier_metrics()` without starting training. Call `evaluate_evaluator()`
directly to check existing weights without training again.

The evaluator defaults to validation images; set `SPLIT = "test"` only for the
final report. This clean evaluator has
independent parameters from the VP guidance classifier, which stays in the
foundation lessons.
