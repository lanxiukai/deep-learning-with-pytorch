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

[Classical RL](reinforcement_learning/1.0_classical_rl/) · [Deep RL](reinforcement_learning/2.0_deep_rl/) · [Model-based RL](reinforcement_learning/3.0_model_based_rl/) · [Search and self-play](reinforcement_learning/4.0_search_and_self_play/)

Classical, deep and model-based RL runs replace `OUTPUT_DIR` under `output/rl/`. Set a new path to keep prior results.
Archived `a2c` denotes one-step AC. Archived `a2c_sync` denotes synchronous multi-environment training.

```bash
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/3.0_mc_control.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.0_td_prediction.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.1_tabular_control.py
uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/4.2_dyna_q.py
uv run --locked --no-sync python reinforcement_learning/2.0_deep_rl/1.0_dqn.py
uv run --locked --no-sync python reinforcement_learning/3.0_model_based_rl/1.0_mpc_cem.py
uv run --locked --no-sync python reinforcement_learning/4.0_search_and_self_play/3.0_alphago_zero.py --size 5
```

Classical experiments write under `output/rl/classical_rl/`.
TD prediction compares TD(0), n-step TD, forward λ-returns and online TD(λ) with accumulating traces on shared trajectories.

[DQN](reinforcement_learning/2.0_deep_rl/1.0_dqn.py), [REINFORCE](reinforcement_learning/2.0_deep_rl/2.0_reinforce.py), [Actor-Critic](reinforcement_learning/2.0_deep_rl/2.1_actor_critic.py), [GAE](reinforcement_learning/2.0_deep_rl/3.0_gae.py), [TRPO](reinforcement_learning/2.0_deep_rl/3.1_trpo.py) and [PPO-Clip](reinforcement_learning/2.0_deep_rl/3.2_ppo_clip.py) use CartPole-v1. [DDPG and TD3](reinforcement_learning/2.0_deep_rl/4.0_ddpg_td3.py) and [SAC](reinforcement_learning/2.0_deep_rl/4.1_sac.py) use continuous force. Deep RL outputs are under `output/rl/deep_rl/`.

On continuous-force CartPole, [MPC with CEM](reinforcement_learning/3.0_model_based_rl/1.0_mpc_cem.py) plans with known dynamics and [PETS](reinforcement_learning/3.0_model_based_rl/2.0_pets.py) plans with a learned ensemble. [MBPO](reinforcement_learning/3.0_model_based_rl/3.0_mbpo.py) uses short model rollouts to train SAC. Results are under `output/rl/model_based_rl/`.

[Rollout and UCT](reinforcement_learning/4.0_search_and_self_play/1.0_mcts.py), [AlphaGo](reinforcement_learning/4.0_search_and_self_play/2.0_alphago.py) and [AlphaGo Zero](reinforcement_learning/4.0_search_and_self_play/3.0_alphago_zero.py) run on CPU and write to `output/rl/search_and_self_play/`. Both Go examples default to 5×5 and accept boards up to 9×9.

## Modern visual generation

Prepare the [AFHQv2 cache](tool_scripts/README.md#afhqv2-for-diffusion-and-modern-generation) and train the [KL autoencoder](visual_generation/4.0_modern_visual_generation/1.0_kl_autoencoder.py). [LDM](visual_generation/4.0_modern_visual_generation/1.2_latent_diffusion.py), [DiT](visual_generation/4.0_modern_visual_generation/3.0_dit.py) and [SiT](visual_generation/4.0_modern_visual_generation/4.0_sit.py) use its frozen latents. FID/KID requires `uv sync --locked --extra diffusion`. Class accuracy requires the [category evaluator](visual_generation/3.0_diffusion_model/4.1_class_evaluator.py).

Use `latest.pth` for inference and keep each generator's paired `codec.pth`. Resume with `RESUME_FROM` set to `training.pth` and `EPOCHS` set to the total.
