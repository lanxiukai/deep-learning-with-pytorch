# Cloud GPU setup

Use an existing Ubuntu x86_64 host with an RTX 5080 or 5090 and a working
NVIDIA driver. Place the repository on persistent storage and run the
[setup script](setup_cloud_gpu.sh) from its root.

```bash
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion --dry-run
export PATH="$HOME/.local/bin:$PATH"
bash tool_scripts/cloud_gpu/setup_cloud_gpu.sh --gpu 5090 --extra diffusion
```

The dry run previews the commands. Setup installs missing host tools, uv, the
pinned Python and locked dependencies, then checks CUDA and BF16.

- The default `core` profile installs runtime dependencies. `--profile examples`
  adds the examples extra. `--profile full` includes all extras and dev tools.
- Repeat `--extra NAME` for each extra you need on every setup run.
  [Available extras](../../pyproject.toml)
- Keep `.cache/cloud-gpu/` or your chosen `--state-dir PATH` on persistent
  storage. It holds the Python interpreter used by `.venv`.

## Training

Prepare or transfer the [dataset](../README.md#dataset-profiles). Open a shell
with `tmux new -s training`, set the lesson's `OUTPUT_DIR` and training
budget, then run the entry.

```bash
uv run --locked --no-sync python visual_generation/4.0_modern_visual_generation/2.0_edm.py
```

Detach with `Ctrl-b d` and reconnect with `tmux attach -t training`. Save
checkpoints, any paired codec or teacher, logs and evaluation results to
persistent storage before releasing the instance through your provider.
