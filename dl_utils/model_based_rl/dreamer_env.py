"""A delayed binary-cue POMDP with an independently testable memory requirement."""

import numpy as np


class CueMemory:
    """Remember the reset cue until a delayed final decision.

    Observation: [cue visible only at reset, elapsed fraction, decision flag,
    independent distractor]. Actions 0/1 have no effect before the decision.
    At the decision, matching the hidden bit pays +1, otherwise -1, and truly
    terminates. An optional earlier external cutoff truncates with reward 0.
    Current decision observations have the same law for either hidden bit.
    """

    observation_dim = 4
    num_actions = 2
    discrete = True

    def __init__(self, delay: int = 4, cutoff: int | None = None):
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 2:
            raise ValueError("delay must be an integer of at least two.")
        if cutoff is not None and (not isinstance(cutoff, int) or cutoff < 1):
            raise ValueError("cutoff must be positive or None.")
        self.delay, self.cutoff = delay, cutoff
        self.rng = np.random.default_rng()
        self.done = True
        self.time = 0
        self.cue = 0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cue = int(self.rng.integers(2))
        self.time, self.done = 0, False
        return self._observation()

    def _observation(self):
        return np.array(
            [
                (2 * self.cue - 1) if self.time == 0 else 0,
                self.time / (self.delay + 1),
                float(self.time == self.delay),
                self.rng.uniform(-0.1, 0.1),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished episode.")
        if (
            isinstance(action, bool)
            or not isinstance(action, (int, np.integer))
            or not 0 <= action < 2
        ):
            raise ValueError("action must be integer 0 or 1.")
        decision = self.time == self.delay
        success = decision and action == self.cue
        reward = (1.0 if success else -1.0) if decision else 0.0
        self.time += 1
        terminated = decision
        truncated = (
            not terminated and self.cutoff is not None and self.time >= self.cutoff
        )
        self.done = terminated or truncated
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {"success": bool(success)},
        )
