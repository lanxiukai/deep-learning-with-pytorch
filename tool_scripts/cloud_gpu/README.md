# Cloud GPU setup

Use an Ubuntu x86_64 host with an RTX 5080 or 5090 and a working NVIDIA
driver. Run from the repository root on persistent storage.

```bash
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion --dry-run
export PATH="$HOME/.local/bin:$PATH"
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion
```

Setup installs host tools, uv, Python and the locked dependencies, then checks
CUDA and BF16. Repeat all required `--extra` flags on each run. Keep
`.cache/cloud-gpu/` or your `--state-dir` on persistent storage for the Python
used by `.venv`. Use `--help` for profiles and options.

After [preparing the data](../README.md#dataset-profiles), set the training
budget and `OUTPUT_DIR` in the selected script.

```bash
uv run --locked --no-sync python visual_generation/4.0_modern_visual_generation/2.0_edm.py
```

Save checkpoints, any paired codec or teacher, and evaluation results before
releasing the instance.
