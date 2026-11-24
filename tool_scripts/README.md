# Tool scripts

Run from the repository root after [setup](../README.md#quick-start).

[CUDA and BF16 check](pytorch_test.py) · [Cloud GPU setup](cloud_gpu/README.md)

## Dataset profiles

[download_dataset.py](download_dataset.py) lists datasets with `--help`. Omitting `--dataset` prepares the full catalog and requires the `examples` extra.

```bash
uv sync --locked --extra celeba
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset celeba glasses
```

### AFHQv2 for diffusion and modern generation

```bash
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset afhqv2
```

Copy the entire `data/afhqv2-128/` directory, including `diffusion_manifest.json`, to the training host. [AFHQv2 source and CC BY-NC 4.0 license](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)
