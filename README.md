# Deep Learning with PyTorch

PyTorch lessons in [deep learning](deep_learning/),
[GANs](visual_generation/1.0_generative_adversarial_network/),
[VAEs](visual_generation/2.0_variational_autoencoder/),
[diffusion and flow models](visual_generation/3.0_diffusion_model/) and
[reinforcement learning](reinforcement_learning/).

## Quick start

From the repository root on Linux x86_64, install the locked environment and
run a CPU example with synthetic data.

```bash
uv sync --locked
uv run --locked --no-sync python deep_learning/0.0_neural_networks/1_linear_regression_concise.py
```

[Shared Python modules](dl_utils/README.md) · [Datasets and GPU checks](tool_scripts/README.md) · [Cloud GPU setup](tool_scripts/cloud_gpu/README.md)

## Reinforcement learning

These CPU experiments follow `7.1a-rl-implementation-plan.md` in
`ai-notebooks@68f5640`. The 7.4x case studies are optional reading.
Implementation and training for 7.4x and A1/A2 are deferred.

| Guide | Lessons |
|---|---|
| 7.2b–e | [Stationary bandits, truncated policy iteration, MC/TD and eligibility traces](reinforcement_learning/1.0_tabular_foundations/) and optional [Dyna-Q](reinforcement_learning/2.0_approximation_and_planning/3.0_dyna_q.py) |
| 7.2f–g | [Linear MC and TD](reinforcement_learning/2.0_approximation_and_planning/1.0_linear_mc_td.py), [uniform rollout](reinforcement_learning/2.0_approximation_and_planning/2.1_rollout.py) and [UCT at matched model-call budgets](reinforcement_learning/2.0_approximation_and_planning/2.2_mcts.py) |
| 7.3a–c | [DQN/DDQN](reinforcement_learning/3.0_deep_control/1.0_dqn.py), [REINFORCE, AC and A2C](reinforcement_learning/3.0_deep_control/2.0_policy_gradient.py), [GAE/PPO](reinforcement_learning/3.0_deep_control/3.0_ppo.py) |

Fresh runs replace their `OUTPUT_DIR` under `output/rl/`. Choose a new path
to keep previous results. Archived `a2c` runs correspond to `ac_one_step`.
Synchronous multistep A2C uses `a2c_sync`.

```bash
uv run --locked --no-sync python reinforcement_learning/2.0_approximation_and_planning/2.2_mcts.py
```

## Modern visual generation

[Modern generation lessons](visual_generation/4.0_modern_visual_generation/) use the
[prepared AFHQv2 cache](tool_scripts/README.md#afhqv2-for-diffusion-and-modern-generation).
Run `uv sync --locked --extra diffusion` for FID/KID. To measure class accuracy,
first train the [clean category evaluator](visual_generation/3.0_diffusion_model/4.1_class_evaluator.py).

| Experiment | Prerequisite |
|---|---|
| LDM, DiT, SiT and iMF | Train the [KL codec](visual_generation/4.0_modern_visual_generation/1.0_kl_autoencoder.py) with LPIPS weights. [SiT/REPA](visual_generation/4.0_modern_visual_generation/4.2_sit_repa.py) also needs frozen DINOv2 weights. |
| [Consistency distillation](visual_generation/4.0_modern_visual_generation/6.0_consistency_distillation.py) and [DMD2](visual_generation/4.0_modern_visual_generation/8.0_dmd2.py) | Train the [EDM teacher](visual_generation/4.0_modern_visual_generation/2.0_edm.py) first. |
| SR3/CDM evaluation with generated low-resolution inputs | Train a [conditional DDPM](visual_generation/3.0_diffusion_model/2.0_class_conditional_ddpm.py) at 64px in its own output directory and set `LOW_CHECKPOINT` to its `ema.pth`. |

Give each recipe its own `OUTPUT_DIR`. Use `latest.pth` for inference. To
resume, set `RESUME_FROM` to `training.pth` and `EPOCHS` to the intended
total. Keep the matching `codec.pth` or `teacher.pth` when copying a run.
Use validation during development and `SPLIT="test"` for the final report.

## Development checks

```bash
uv run --locked --no-sync ruff check .
uv run --locked --no-sync ruff format --check .
uv run --locked --no-sync pyright
```

## References

- [Dive into Deep Learning](https://d2l.ai) · [Deep Learning](https://www.deeplearningbook.org)
- [Deep Generative Modeling](https://link.springer.com/book/10.1007/978-3-031-64087-2) · [Learn Generative AI with PyTorch](https://www.manning.com/books/learn-generative-ai-with-pytorch)
- [Mathematical Foundations of Reinforcement Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning) · [Reinforcement Learning: An Introduction](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [Hands-On Modern RL](https://github.com/walkinglabs/hands-on-modern-rl)
