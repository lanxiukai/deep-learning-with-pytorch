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

[Classical RL](reinforcement_learning/1.0_classical_rl/) · [Value approximation and deep RL](reinforcement_learning/2.0_deep_rl/)

Fresh runs replace `OUTPUT_DIR` under `output/rl/`. Set a new path to keep prior results.
Archived `a2c` denotes one-step AC. Archived `a2c_sync` denotes synchronous multi-environment training.

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/3.0_mc_control.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.0_td_prediction.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.1_tabular_control.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/4.0_gae.py
```

Classical experiments write under `output/rl/classical_rl/`.
TD prediction compares TD(0), n-step TD, forward λ-returns and online TD(λ) with accumulating traces on shared trajectories.

The [linear MC/TD](reinforcement_learning/2.0_deep_rl/1.0_linear_mc_td.py), [TD projection](reinforcement_learning/2.0_deep_rl/1.1_linear_td_projection.py), [DQN/DDQN](reinforcement_learning/2.0_deep_rl/2.0_dqn_ddqn.py), [REINFORCE](reinforcement_learning/2.0_deep_rl/3.0_reinforce.py), [Actor–Critic](reinforcement_learning/2.0_deep_rl/3.1_actor_critic.py), [GAE](reinforcement_learning/2.0_deep_rl/4.0_gae.py) and [PPO-Clip](reinforcement_learning/2.0_deep_rl/4.1_ppo_clip.py) examples write under `output/rl/deep_rl/`.

## Modern visual generation

Prepare the [AFHQv2 cache](tool_scripts/README.md#afhqv2-for-diffusion-and-modern-generation). Each [training script](visual_generation/4.0_modern_visual_generation/) lists its required weights. FID/KID requires `uv sync --locked --extra diffusion`. Class accuracy requires the [category evaluator](visual_generation/3.0_diffusion_model/4.1_class_evaluator.py).

Use `latest.pth` for inference. Resume with `RESUME_FROM` set to `training.pth` and `EPOCHS` set to the total. Keep paired codecs or teachers with the run.
