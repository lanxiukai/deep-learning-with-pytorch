# Tool scripts

Run tools from the repository root after the [project setup](../README.md#quick-start).

| Tool | Use |
|---|---|
| [pytorch_test.py](pytorch_test.py) | Check CUDA and BF16. Select an RTX target with `--gpu 4070ti`, `--gpu 5080` or `--gpu 5090`. |
| [download_dataset.py](download_dataset.py) | Download lesson datasets and build their caches under `data/`. |
| [sgd_animation.py](sgd_animation.py) | Write `output/sgd_animation.gif`. |
| [word_frequency.py](word_frequency.py) | Prepare `time-machine` first, then run the script to write `output/word_frequency.png`. |
| [Cloud GPU setup](cloud_gpu/README.md) | Prepare an existing RTX 5080/5090 host. |

## Dataset profiles

Pass one or more names after `--dataset`. Omitting it prepares the full catalog,
which requires `uv sync --locked --extra examples`. For CelebA and glasses,
the `celeba` extra is sufficient.

```bash
uv sync --locked --extra celeba
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset celeba glasses
```

CelebA preparation builds the CycleGAN hair-color splits. Glasses preparation
applies the reviewed label corrections and creates `data/glasses-256/`.

### AFHQv2 for diffusion and modern generation

```bash
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset afhqv2
```

The downloader stores originals in `data/afhqv2/` and builds `data/afhqv2-128/`
for training. Rerun the command to fill missing files. Transfer the whole 128px
cache, including `diffusion_manifest.json`, when moving to another host.
The dataset uses CC BY-NC 4.0. [AFHQv2 source and license](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)
