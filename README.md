# Deep Learning with PyTorch

This repository contains runnable PyTorch examples organized by topic.

- [Deep learning](deep_learning/) covers neural network architectures, optimization and computational performance.
- [Visual generation](visual_generation/) covers energy-based models, GANs, autoencoders and diffusion. The latent generation examples use a pretrained autoencoder. Keep its codec with the generator checkpoints.
- [Reinforcement learning](reinforcement_learning/) covers classical methods, deep RL, search and self-play. Classical and deep RL runs replace their output directory under `output/rl/`. Choose a fresh `OUTPUT_DIR` to keep earlier results.

## Quick start

Run from the repository root on Linux x86_64.

```bash
uv sync --locked
uv run --locked --no-sync python deep_learning/0.0_neural_networks/1_linear_regression_concise.py
```

[Shared modules](dl_utils/README.md) · [Datasets and GPU checks](tool_scripts/README.md) · [Cloud GPU setup](tool_scripts/cloud_gpu/README.md)
