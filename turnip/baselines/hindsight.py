"""Hindsight (oracle) upper bound: sell at the week's maximum price.

This policy cheats on purpose — it reads ``info["privileged"]["week_prices"]``,
which no real agent can see. It is the unreachable ceiling used to normalise
results ("ratio to the hindsight bound", spec section 4.4) and to check the
pipeline: nothing may score above it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from turnip.policy import Policy, privileged_of, state_of


class HindsightPolicy(Policy):
    """Buy 100% on Sunday and sell 100% at the best slot of that week."""

    name = "hindsight"

    def reset(self, info: Mapping[str, object]) -> None:
        """Stateless: the best slot is recomputed for each week from the prices."""

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Sell at the maximum-price slot (ties broken towards Monday)."""
        state = state_of(info)
        phase = int(state["phase"])  # type: ignore[arg-type]
        if phase == 0:
            return 4
        prices = np.asarray(privileged_of(info)["week_prices"], dtype=np.int64)
        best_slot = int(np.argmax(prices))
        return 4 if phase == best_slot + 1 else 0
