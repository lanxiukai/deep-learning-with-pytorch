# Cloud GPU setup

Run from the repository root on persistent storage. Use Ubuntu x86_64 with an RTX 5080 or 5090 and a working NVIDIA driver.

```bash
export PATH="$HOME/.local/bin:$PATH"
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh
```

The script sets up the locked environment and checks the GPU. Include all extras your examples need on each run. Use `--help` for setup options.

Keep the setup state directory (default `.cache/cloud-gpu/`) on persistent storage so the virtual environment can find Python. [Prepare the data](../README.md#dataset-preparation) before training and save checkpoints and results before releasing the instance.
