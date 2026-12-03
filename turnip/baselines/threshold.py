"""The required simple threshold rule (spec section 5.1).

Buy 100% on Sunday; sell 100% the first time the price reaches ``theta * base``;
otherwise sell everything at Saturday PM.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from turnip.policy import Policy, state_of
from turnip.price_generator import N_SLOTS

SELL_ALL = 4
SELL_HALF = 2
WAIT = 0


class ThresholdPolicy(Policy):
    """Sell when ``price / base >= theta``, else at the last slot of the week.

    Parameters
    ----------
    theta
        Main selling threshold, in units of the week's base price. The spec's
        reference value is ``theta ~ 2.0`` (about 55% profit per turnip).
    fallback_slot
        Slot used when the threshold is never reached (default: 11 = Saturday PM).
    partial_threshold, partial_action
        Optional second threshold: when ``price / base >= partial_threshold``,
        sell ``partial_action / 4`` of the inventory (default ``None`` = the
        single-threshold rule).

    Notes
    -----
    The rule is deterministic and never looks at the hidden pattern, so it is a
    fair "no learning, no rules" reference for the RL agents.
    """

    def __init__(
        self,
        theta: float = 2.0,
        *,
        fallback_slot: int = N_SLOTS - 1,
        partial_threshold: float | None = None,
        partial_action: int = SELL_HALF,
    ) -> None:
        if not 0 <= int(fallback_slot) < N_SLOTS:
            raise ValueError(f"fallback_slot must be in 0..{N_SLOTS - 1}")
        if theta <= 0:
            raise ValueError("theta must be positive")
        self.theta = float(theta)
        self.fallback_slot = int(fallback_slot)
        self.partial_threshold = None if partial_threshold is None else float(partial_threshold)
        self.partial_action = int(partial_action)
        suffix = "" if self.partial_threshold is None else f"+{self.partial_threshold:.2f}"
        self.name = f"threshold_{self.theta:.2f}{suffix}"

    def reset(self, info: Mapping[str, object]) -> None:
        """Stateless policy."""

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Buy 100% on Sunday, otherwise apply the threshold rule."""
        state = state_of(info)
        phase = int(state["phase"])  # type: ignore[arg-type]
        if phase == 0:
            return SELL_ALL  # on Sunday, action 4 = spend the whole budget

        held = int(state["held"])  # type: ignore[arg-type]
        if held <= 0:
            return WAIT

        ratio = float(state["price_ratio"])  # type: ignore[arg-type]

        if self.partial_threshold is not None and ratio >= self.partial_threshold:
            # Never sell a fraction smaller than the remaining inventory.
            return self.partial_action if (held * self.partial_action) // 4 > 0 else SELL_ALL
        if ratio >= self.theta:
            return SELL_ALL
        if phase == self.fallback_slot + 1:
            return SELL_ALL
        return WAIT
