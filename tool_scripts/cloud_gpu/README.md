# Cloud GPU setup

Run from the repository root on persistent storage. Use Ubuntu x86_64 with an RTX 5080 or 5090 and a working NVIDIA driver.

```bash
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion --dry-run
export PATH="$HOME/.local/bin:$PATH"
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion
```

Repeat all required `--extra` flags on each run. Keep `.cache/cloud-gpu/` or your `--state-dir` on persistent storage so `.venv` can find Python.

[Prepare the data](../README.md#dataset-profiles) and set the training script's `OUTPUT_DIR`. Save checkpoints, paired codecs or teachers, and results before releasing the instance.
