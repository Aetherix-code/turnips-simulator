"""Full buy on Sunday, sell everything at one fixed slot."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from turnip.policy import Policy, state_of
from turnip.price_generator import N_SLOTS


class FixedSlotPolicy(Policy):
    """Buy 100% on Sunday and sell 100% at slot ``slot`` (0 = Monday AM).

    Sweeping ``slot`` over ``0..11`` answers the question "what is it worth not
    to think about timing at all?" — the spec's reference value for a fixed
    Wednesday sale is about 9% profit per turnip with ~53% losing weeks.
    """

    def __init__(self, slot: int = 4) -> None:
        slot = int(slot)
        if not 0 <= slot < N_SLOTS:
            raise ValueError(f"slot must be in 0..{N_SLOTS - 1}, got {slot}")
        self.slot = slot
        self.name = f"fixed_slot_{slot:02d}"

    def reset(self, info: Mapping[str, object]) -> None:
        """Stateless policy."""

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Buy everything on Sunday, sell everything on the chosen slot."""
        phase = int(state_of(info)["phase"])  # type: ignore[arg-type]
        if phase == 0 or phase == self.slot + 1:
            return 4
        return 0


def best_fixed_slot(
    profits_by_slot: Mapping[int, float],
    *,
    slot: int | None = None,
) -> int:
    """Return the slot with the highest mean profit ratio (ties -> earliest slot).

    Helper used after an evaluation sweep; kept here so the logic lives next to
    :class:`FixedSlotPolicy`.
    """
    if slot is not None:
        return int(slot)
    if not profits_by_slot:
        raise ValueError("profits_by_slot is empty")
    best = max(profits_by_slot.items(), key=lambda item: (item[1], -item[0]))
    return int(best[0])
