"""Age-labelled synthetic replay for model-based policy updates."""

import numpy as np

from dl_utils.deep_rl.replay import ReplayBuffer


class ModelReplay:
    def __init__(self, capacity, observation_dim, action_dim):
        self.buffer = ReplayBuffer(capacity, observation_dim, action_dim)
        self.born_at = np.zeros(capacity, dtype=np.int64)
        self.origin_index = np.zeros(capacity, dtype=np.int64)
        self.depth = np.zeros(capacity, dtype=np.int64)
        self.generation, self.refreshed_at = 0, 0

    def __len__(self):
        return len(self.buffer)

    def clear(self, real_step):
        self.buffer = ReplayBuffer(
            self.buffer.capacity, self.buffer.observation_dim, self.buffer.action_dim
        )
        self.generation += 1
        self.refreshed_at = real_step

    def add(
        self,
        observation,
        action,
        reward,
        successor,
        terminated,
        truncated,
        *,
        real_step,
        origin_index,
        depth,
    ):
        cursor = self.buffer.cursor
        self.buffer.add(observation, action, reward, successor, terminated, truncated)
        self.born_at[cursor], self.origin_index[cursor], self.depth[cursor] = (
            real_step,
            origin_index,
            depth,
        )

    def sample(self, batch_size, rng, *, real_step):
        batch = self.buffer.sample(batch_size, rng)
        indices = batch["indices"]
        batch["model_age"] = real_step - self.born_at[indices]
        batch["origin_index"] = self.origin_index[indices].copy()
        batch["model_depth"] = self.depth[indices].copy()
        return batch

    def state_dict(self):
        size = len(self.buffer)
        return {
            "buffer": self.buffer.state_dict(),
            "born_at": self.born_at[:size].copy(),
            "origin_index": self.origin_index[:size].copy(),
            "depth": self.depth[:size].copy(),
            "generation": self.generation,
            "refreshed_at": self.refreshed_at,
        }

    def load_state_dict(self, state):
        self.buffer.load_state_dict(state["buffer"])
        size = len(self.buffer)
        self.born_at[:size] = state["born_at"]
        self.origin_index[:size] = state["origin_index"]
        self.depth[:size] = state["depth"]
        self.generation, self.refreshed_at = state["generation"], state["refreshed_at"]


def add_model_batch(
    pool,
    states,
    actions,
    rewards,
    successors,
    terminated,
    truncated,
    origins,
    members,
    *,
    real_step,
    depth,
):
    """Add synthetic transitions to replay and yield them with their provenance."""
    for index in range(len(states)):
        transition = (
            states[index].numpy(),
            actions[index].numpy(),
            float(rewards[index]),
            successors[index].numpy(),
            bool(terminated[index]),
            bool(truncated[index]),
        )
        origin = int(origins[index])
        pool.add(*transition, real_step=real_step, origin_index=origin, depth=depth)
        yield (
            *transition,
            origin,
            depth,
            real_step,
            pool.generation,
            int(members[index]),
        )
