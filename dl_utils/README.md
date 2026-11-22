# `dl_utils`

Shared Python modules for the numbered lessons. The
[project setup](../README.md#quick-start) installs this package in editable mode.

| Modules | Purpose |
|---|---|
| [d2l](d2l/) | Textbook helpers for neural networks, optimization and language models |
| [data](data/) | Dataset downloads, preparation, transforms and loaders |
| [classical_rl](classical_rl/) | Tabular prediction and control, linear approximation, Dyna and tree search |
| [deep_rl](deep_rl/) | DQN/DDQN, policy gradients, AC/A2C and PPO |
| [ebm](ebm/), [gan](gan/), [vae](vae/), [diffusion](diffusion/) | Generative models, training objectives and samplers |
| [runtime](runtime/), [training](training/) | Devices, random seeds, precision, metrics and checkpoints |
| [inference](inference/), [evaluation](evaluation/), [plot](plot/) | Batched inference, quality metrics and figures |
| [filesystem](filesystem/) | Project paths and output directories |

Lesson scripts set experiment budgets and output paths. Keep downloads,
directory resets and seed changes explicit in the calling script.
