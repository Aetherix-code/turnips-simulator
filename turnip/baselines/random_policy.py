"""Random action baseline — the lower bound of the comparison."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from turnip.policy import Policy


class RandomPolicy(Policy):
    """Uniformly random action at every decision point.

    Buying and selling randomly mostly produces spoilage, which makes this a
    useful floor: any real agent must beat it clearly.
    """

    def __init__(self, seed: int | None = 0, n_actions: int = 5) -> None:
        self.name = "random"
        self._n_actions = int(n_actions)
        self._rng = np.random.default_rng(seed)

    def reset(self, info: Mapping[str, object]) -> None:
        """Nothing to reset: the stream of random actions is not episode-specific."""

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Return a uniformly random action index."""
        return int(self._rng.integers(0, self._n_actions))
