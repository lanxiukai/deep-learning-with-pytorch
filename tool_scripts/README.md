# Tool scripts

Run from the repository root after [setup](../README.md#quick-start).

| Tool | Use |
|---|---|
| [pytorch_test.py](pytorch_test.py) | Check CUDA and BF16. GPU targets are `4070ti`, `5080` and `5090`. |
| [sgd_animation.py](sgd_animation.py) | Write `output/sgd_animation.gif`. |
| [word_frequency.py](word_frequency.py) | Plot word counts from the `time-machine` dataset in `output/word_frequency.png`. |
| [Cloud GPU setup](cloud_gpu/README.md) | Prepare an existing RTX 5080/5090 host. |

## Dataset profiles

Pass dataset names to [download_dataset.py](download_dataset.py). Omitting
`--dataset` prepares the full catalog and requires the `examples` extra.

```bash
uv sync --locked --extra celeba
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset celeba glasses
```

### AFHQv2 for diffusion and modern generation

```bash
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset afhqv2
```

Transfer the complete `data/afhqv2-128/` cache, including `diffusion_manifest.json`,
to the training host. The dataset uses CC BY-NC 4.0. [AFHQv2 source and license](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)
