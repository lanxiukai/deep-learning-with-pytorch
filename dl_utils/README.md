# `dl_utils`

[Project setup](../README.md#quick-start) installs `dl_utils` in editable mode.

[Data loading](data/) · [Training](training/) · [Inference](inference/) · [Evaluation](evaluation/)

## Classical reinforcement learning

[Bandits](classical_rl/bandits.py) · [Dynamic programming](classical_rl/dynamic_programming.py) · [Monte Carlo](classical_rl/monte_carlo.py) · [Temporal differences](classical_rl/temporal_difference.py) · [Dyna-Q](classical_rl/dyna.py)

[MDP models](classical_rl/tabular.py) · [Policy and return calculations](classical_rl/rl_math.py) · [Trajectory sampling](classical_rl/sampling.py) · [Experiment RNGs](classical_rl/experiment_support.py)

## Deep reinforcement learning

[DQN](deep_rl/dqn.py) · [REINFORCE and Actor-Critic](deep_rl/policy_gradient.py) · [GAE and PPO](deep_rl/ppo.py) · [DDPG and TD3](deep_rl/deterministic_policy_gradient.py) · [SAC](deep_rl/soft_actor_critic.py)

[CartPole environments](deep_rl/environments.py) · [Networks](deep_rl/networks.py) · [Replay and trajectory sampling](deep_rl/sampling.py) · [Evaluation and trajectories](deep_rl/experiment_support.py) · [Episodic policy experiments](deep_rl/policy_experiment.py)

## Model-based reinforcement learning

[MPC and CEM](model_based_rl/planning.py) · [Probabilistic dynamics](model_based_rl/dynamics.py) · [MBPO replay](model_based_rl/mbpo.py)

## Search and self-play

[Rollout and UCT](tree_search/planning.py) · [Go rules](tree_search/go.py) · [PUCT](tree_search/go_search.py) · [AlphaGo](tree_search/alphago.py) · [AlphaGo Zero](tree_search/alphago_zero.py)
