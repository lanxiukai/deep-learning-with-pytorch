"""Multi-step shared-goal control with local dynamics and a coupled team reward."""

import numpy as np


class CooperativeReach:
    """Two agents move along four cells; both must reach cell3 within six steps.

    Local input: own position one-hot, public time-to-go and own public identity.
    Each own transition is Markov; moving towards the fixed goal needs no memory.
    Team reward remains coupled, so local observations are not independent MDPs.
    Full state contains both positions and time and is for the training mixer.
    """

    num_agents = 2
    num_actions = 3  # stay, right, left
    observation_dim = 7
    state_dim = 9

    def __init__(self, horizon=6):
        self.horizon = horizon
        self.positions = np.zeros(2, dtype=int)
        self.steps, self.finished = 0, True

    def observations(self):
        time = 1 - self.steps / self.horizon
        return np.stack(
            [
                np.r_[np.eye(4)[position], time, np.eye(2)[agent]]
                for agent, position in enumerate(self.positions)
            ]
        ).astype(np.float32)

    def state(self):
        return np.r_[
            np.eye(4)[self.positions].reshape(-1), 1 - self.steps / self.horizon
        ].astype(np.float32)

    def legal_actions(self):
        legal = np.zeros((2, 3), dtype=bool)
        if self.finished:
            return legal
        legal[:, 0] = True
        legal[:, 1] = self.positions < 3
        legal[:, 2] = (self.positions > 0) & (self.positions < 3)
        return legal

    def reset(self, seed=None):
        self.positions = np.random.default_rng(seed).integers(0, 2, size=2)
        self.steps, self.finished = 0, False
        return self.observations(), self.state(), self.legal_actions()

    def step(self, actions):
        actions = np.asarray(actions)
        if (
            self.finished
            or actions.shape != (2,)
            or actions.dtype.kind not in "iu"
            or (actions < 0).any()
            or (actions >= 3).any()
            or not self.legal_actions()[np.arange(2), actions].all()
        ):
            raise ValueError(
                "A synchronous legal action is required for each active agent."
            )
        old_potential = float(np.prod(self.positions / 3))
        self.positions += np.array([0, 1, -1])[actions]
        self.steps += 1
        success = bool((self.positions == 3).all())
        timed_out = self.steps >= self.horizon
        self.finished = success or timed_out
        # One team reward, with non-additive progress and a joint completion event.
        reward = (
            0.2 * (float(np.prod(self.positions / 3)) - old_potential)
            - 0.02
            + float(success)
            - 0.5 * float(timed_out and not success)
        )
        return (
            self.observations(),
            self.state(),
            self.legal_actions(),
            reward,
            self.finished,
            False,
            {"success": success, "steps": self.steps},
        )
