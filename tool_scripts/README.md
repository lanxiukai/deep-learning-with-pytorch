# Tool scripts

Use these tools to prepare datasets and [check the PyTorch GPU runtime](pytorch_test.py). Run them from the repository root after [project setup](../README.md#quick-start). For a cloud training host, follow the [cloud GPU setup guide](cloud_gpu/README.md).

## Dataset preparation

Use `--dataset` to select the data an example needs. Run the downloader with `--help` to list supported datasets. Omitting the selection prepares the full catalog and requires `uv sync --locked --extra examples`.

```bash
uv run --locked --no-sync python tool_scripts/download_dataset.py --dataset afhqv2
```

When training on another host, copy the entire prepared cache. For AFHQv2, this is `data/afhqv2-128/`. [AFHQv2 source and CC BY-NC 4.0 license](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)
