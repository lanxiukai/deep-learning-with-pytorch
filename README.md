# Deep Learning with PyTorch

Learn the basics of deep learning with runnable PyTorch examples. Start with linear regression, then choose a topic below. Selected examples have been verified through training runs and numerical tests.

- [Deep learning foundations](deep_learning/) — Explore computer vision and sequence modeling with CNNs, recurrent networks, attention, and Transformers.
- [Image generation](visual_generation/) — Generate images with energy-based models, GANs, VAEs, diffusion, and flow matching.
- [Reinforcement learning](reinforcement_learning/) — Train agents with tabular methods and deep RL, then explore tree search and self-play.

## Quick start

Run from the repository root on Linux x86_64.

```bash
uv sync --locked
uv run --locked --no-sync python deep_learning/0.0_neural_networks/1_linear_regression_concise.py
```

[TRPO](reinforcement_learning/2.0_deep_rl/3.0_trpo.py) and [PPO](reinforcement_learning/2.0_deep_rl/3.1_ppo.py) default to LunarLander-v3. Use a C++ compiler and the optional `lander` dependencies for Box2D, or pass `--cartpole` for a smaller run with the base installation.

```bash
uv run --locked --extra lander python reinforcement_learning/2.0_deep_rl/3.1_ppo.py
```

[Shared modules](dl_utils/README.md) · [Datasets and GPU checks](tool_scripts/README.md) · [Cloud GPU setup](tool_scripts/cloud_gpu/README.md)

## Books and reference code

### Deep learning

- Aston Zhang et al., [Dive into Deep Learning](https://d2l.ai/) ([notebooks and code](https://github.com/d2l-ai/d2l-en)).
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, [Deep Learning](https://www.deeplearningbook.org/).

### Visual generation

- Jakub M. Tomczak, [Deep Generative Modeling](https://link.springer.com/book/10.1007/978-3-031-64087-2).
- Mark Liu, [Learn Generative AI with PyTorch](https://www.manning.com/books/learn-generative-ai-with-pytorch).

### Reinforcement learning

- Richard S. Sutton and Andrew G. Barto, [Reinforcement Learning: An Introduction](https://mitpress.mit.edu/9780262039246/reinforcement-learning/), second edition.
- Shiyu Zhao, [Mathematical Foundations of Reinforcement Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning).
- [Hands-on Reinforcement Learning](https://hrl.boyuai.com/) ([notebooks](https://github.com/boyu-ai/Hands-on-RL)).
- [Hands-On Modern RL](https://walkinglabs.github.io/hands-on-modern-rl/) ([code and notebooks](https://github.com/walkinglabs/hands-on-modern-rl)).
