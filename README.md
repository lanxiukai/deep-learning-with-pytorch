# Deep Learning with PyTorch

PyTorch examples for [deep learning](deep_learning/), [visual generation](visual_generation/) and [reinforcement learning](reinforcement_learning/).

## Quick start

Run from the repository root on Linux x86_64.

```bash
uv sync --locked
uv run --locked --no-sync python deep_learning/0.0_neural_networks/1_linear_regression_concise.py
```

[Shared modules](dl_utils/README.md) · [Datasets and GPU checks](tool_scripts/README.md) · [Cloud GPU setup](tool_scripts/cloud_gpu/README.md)

## Reinforcement learning

- [Tabular learning](reinforcement_learning/1.0_tabular_foundations/) covers bandits, dynamic programming, MC/TD prediction and control, and eligibility traces.
- [Approximation and planning](reinforcement_learning/2.0_approximation_and_planning/) covers linear value prediction, rollout, UCT and Dyna.
- [Deep control](reinforcement_learning/3.0_deep_control/) compares DQN/DDQN, REINFORCE and actor–critic, and PPO with GAE.

Fresh runs replace the script's `OUTPUT_DIR` under `output/rl/`. Choose a new path
to keep earlier results. Archived `a2c` runs used one-step AC. Synchronous A2C uses `a2c_sync`.

```bash
uv run --locked --no-sync python reinforcement_learning/2.0_approximation_and_planning/2.2_mcts.py
```

## Modern visual generation

Prepare the [AFHQv2 cache](tool_scripts/README.md#afhqv2-for-diffusion-and-modern-generation).
For FID/KID run `uv sync --locked --extra diffusion`. Class accuracy requires
the [clean category evaluator](visual_generation/3.0_diffusion_model/4.1_class_evaluator.py).

| Models | Prerequisite |
|---|---|
| LDM, DiT, SiT, iMF | Train the [KL codec](visual_generation/4.0_modern_visual_generation/1.0_kl_autoencoder.py) with LPIPS weights. SiT/REPA also requires frozen DINOv2 weights. |
| Consistency distillation, DMD2 | Train the [EDM teacher](visual_generation/4.0_modern_visual_generation/2.0_edm.py). |
| SR3/CDM with generated inputs | Train a [64px conditional DDPM](visual_generation/3.0_diffusion_model/2.0_class_conditional_ddpm.py) in a separate directory and set `LOW_CHECKPOINT` to its `ema.pth`. |

Use `latest.pth` for inference. To resume, set `RESUME_FROM` to `training.pth`
and `EPOCHS` to the intended total. Copy any paired codec or teacher with the run.
