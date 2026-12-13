"""Observation builders for :class:`turnip.env.TurnipEnv`.

The observation is a flat ``float32`` vector. Its layout depends on two
settings:

* ``obs_mode`` — *what the agent is allowed to see*:
  ``"min"`` (memoryless), ``"hist"`` (min + price history), ``"belief"``
  (min + Bayesian posterior, supplied by a pluggable provider), and
  ``"pattern_known"`` (min + the true pattern, sanity level L0 only).
* ``level`` — ``"L0"``/``"L1"`` are one week, ``"L2"`` is a chain of weeks and
  adds the week index (and, for ``hist``, the previous week's price vector).

Design note
-----------
``min`` is deliberately the observation used by **both** PPO variants (with and
without memory). That way the only difference between them is the recurrent
network, which is what the project wants to measure (spec section 3.5).

Every feature is documented with its bounds in :func:`feature_blocks`, so the
``Box`` space, the clipping and the report all come from a single source of
truth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from turnip.price_generator import N_PATTERNS, N_SLOTS

OBS_MODES: tuple[str, ...] = ("min", "hist", "belief", "pattern_known")
LEVELS: tuple[str, ...] = ("L0", "L1", "L2")

N_DECISION_POINTS = N_SLOTS + 1
"""13 = Sunday (buy) plus the 12 selling slots (Monday AM .. Saturday PM)."""

_MAX_PRICE_RATIO = 8.0
"""Prices are at most ``6.0 * 110`` with ``base >= 90``, i.e. a ratio of 7.34."""

_MAX_INVENTORY_RATIO = 20.0
_MAX_WEALTH_RATIO = 20.0

# Longest configured L2 episode (``L2_12`` in ``configs/env.yaml``). The Box is
# shared by every L2 horizon, so the bound uses this horizon rather than 4.
_L2_SUPPORTED_WEEKS = 12
# ``intceil(randfloat(2, 6) * base)`` is at most ``6 * base``.
_L2_MAX_SALE_MULTIPLE = 6.0
# Default and configured income is ``B0 // 20``.
_L2_MAX_INCOME_RATIO = 1.0 / 20.0


def _l2_max_resource_ratio() -> float:
    """Largest ``bells / B0`` the configured L2 rules can produce.

    Full investment followed by a sale at 6 times the purchase price multiplies
    wealth by at most 6. Inventory at purchase cost never exceeds the cash it
    was bought with, so the same ceiling covers ``held * base / B0``. Income is
    paid at the start of every week after the first. After ``H`` sales and
    ``H - 1`` income payments,

    ``R <= 6**H + (1/20) * 6 * (6**(H - 1) - 1) / 5``.
    """
    sale = _L2_MAX_SALE_MULTIPLE
    earlier = sale ** (_L2_SUPPORTED_WEEKS - 1)
    compounded = sale * earlier
    from_income = _L2_MAX_INCOME_RATIO * sale * (earlier - 1.0) / (sale - 1.0)
    return compounded + from_income


_L2_MAX_RESOURCE_RATIO = _l2_max_resource_ratio()
# One float32 step above ``log1p(R)`` so rounding cannot clip a legal value.
_L2_LOG_RESOURCE_HIGH = float(
    np.nextafter(np.float32(math.log1p(_L2_MAX_RESOURCE_RATIO)), np.float32(np.inf))
)


@dataclass(frozen=True)
class FeatureBlock:
    """One contiguous block of the observation vector, with its value bounds."""

    name: str
    size: int
    low: float
    high: float


def validate(obs_mode: str, level: str) -> None:
    """Raise ``ValueError`` for an unknown observation mode or level."""
    if obs_mode not in OBS_MODES:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if obs_mode == "pattern_known" and level != "L0":
        raise ValueError("obs_mode='pattern_known' is only allowed on level 'L0'")


def feature_blocks(obs_mode: str, level: str) -> tuple[FeatureBlock, ...]:
    """Return the ordered feature blocks of an observation.

    ``min`` (17 features on L0/L1, 18 on L2)::

        phase_onehot          13   one-hot over {Sun, Mon AM, ..., Sat PM}
        price_ratio            1   current price / base (1.0 on Sunday)
        base_scaled            1   base / 100          (0.90 .. 1.10)
        inventory_ratio        1   held * base / B0 on L0/L1; log1p of that on L2
        wealth_scaled          1   bells / B0 on L0/L1; log1p of that on L2
        week_fraction          1   week_index / (n_weeks - 1)   [L2 only]

    ``hist`` adds, after ``min``::

        history_ratios        12   price / base of the slots seen so far, else 0
        history_mask          12   1 for slots already observed, else 0
        prev_week_ratios      12   previous week's full ratio vector [L2 only]

    ``belief`` adds (after ``min``)::

        belief                 4   P(pattern | prices so far)
        expected_future_max    1   E[future max ratio | prices so far] (hindsight value)

    ``pattern_known`` adds (after ``min``)::

        pattern_onehot         4   one-hot of the current week's hidden pattern
    """
    validate(obs_mode, level)
    if level == "L2":
        inventory_high = _L2_LOG_RESOURCE_HIGH
        wealth_high = _L2_LOG_RESOURCE_HIGH
    else:
        inventory_high = _MAX_INVENTORY_RATIO
        wealth_high = _MAX_WEALTH_RATIO
    blocks: list[FeatureBlock] = [
        FeatureBlock("phase_onehot", N_DECISION_POINTS, 0.0, 1.0),
        FeatureBlock("price_ratio", 1, 0.0, _MAX_PRICE_RATIO),
        FeatureBlock("base_scaled", 1, 0.5, 1.5),
        FeatureBlock("inventory_ratio", 1, 0.0, inventory_high),
        FeatureBlock("wealth_scaled", 1, 0.0, wealth_high),
    ]
    if level == "L2":
        blocks.append(FeatureBlock("week_fraction", 1, 0.0, 1.0))

    if obs_mode == "hist":
        blocks.append(FeatureBlock("history_ratios", N_SLOTS, 0.0, _MAX_PRICE_RATIO))
        blocks.append(FeatureBlock("history_mask", N_SLOTS, 0.0, 1.0))
        if level == "L2":
            blocks.append(FeatureBlock("prev_week_ratios", N_SLOTS, 0.0, _MAX_PRICE_RATIO))
    elif obs_mode == "belief":
        blocks.append(FeatureBlock("belief", N_PATTERNS, 0.0, 1.0))
        blocks.append(FeatureBlock("expected_future_max", 1, 0.0, _MAX_PRICE_RATIO))
    elif obs_mode == "pattern_known":
        blocks.append(FeatureBlock("pattern_onehot", N_PATTERNS, 0.0, 1.0))

    return tuple(blocks)


def obs_dim(obs_mode: str, level: str) -> int:
    """Length of the observation vector."""
    return int(sum(block.size for block in feature_blocks(obs_mode, level)))


def obs_bounds(obs_mode: str, level: str) -> tuple[np.ndarray, np.ndarray]:
    """``(low, high)`` vectors of the ``Box`` observation space."""
    blocks = feature_blocks(obs_mode, level)
    low = np.concatenate([np.full(b.size, b.low) for b in blocks]).astype(np.float32)
    high = np.concatenate([np.full(b.size, b.high) for b in blocks]).astype(np.float32)
    return low, high


def obs_layout(obs_mode: str, level: str) -> dict[str, slice]:
    """Name -> slice mapping, so agents/report can refer to features by name."""
    layout: dict[str, slice] = {}
    offset = 0
    for block in feature_blocks(obs_mode, level):
        layout[block.name] = slice(offset, offset + block.size)
        offset += block.size
    return layout


# --------------------------------------------------------------------------- #
# Context and builder
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ObsContext:
    """Everything the observation builder may read.

    Note that there is **no** privileged field here on purpose: the belief is
    produced by a provider that only sees this context, so a future Bayesian
    filter cannot accidentally leak the true pattern. The true pattern is only
    ever put in the context (and therefore used) on level ``L0``.
    """

    obs_mode: str
    level: str
    phase: int
    """0 = Sunday (buy), 1..12 = selling slot ``phase - 1``; 13 = episode finished."""
    week_index: int
    n_weeks: int
    base: int
    price_ratio: float
    held: int
    bells: float
    budget: float
    """``B0``, the initial budget used for normalisation."""
    history_ratios: np.ndarray
    history_mask: np.ndarray
    prev_week_ratios: np.ndarray
    true_pattern: int | None = None
    belief: np.ndarray | None = None
    expected_future_max: float | None = None

    @property
    def slot(self) -> int | None:
        """Current selling slot (``None`` on Sunday / after the episode)."""
        return self.phase - 1 if 1 <= self.phase <= N_SLOTS else None


def _phase_onehot(phase: int) -> np.ndarray:
    vec = np.zeros(N_DECISION_POINTS, dtype=np.float64)
    vec[min(max(int(phase), 0), N_SLOTS)] = 1.0
    return vec


def build_observation(ctx: ObsContext) -> np.ndarray:
    """Assemble the flat observation vector described by :func:`feature_blocks`."""
    blocks = feature_blocks(ctx.obs_mode, ctx.level)
    base = float(max(ctx.base, 1))
    budget = max(ctx.budget, 1.0)
    inventory_ratio = float(ctx.held) * base / budget
    wealth_ratio = float(ctx.bells) / budget
    if ctx.level == "L2":
        # Natural log. Actual bells and inventory are unchanged; only this view is.
        inventory_ratio = math.log1p(inventory_ratio)
        wealth_ratio = math.log1p(wealth_ratio)
    values: dict[str, np.ndarray | float] = {
        "phase_onehot": _phase_onehot(ctx.phase),
        "price_ratio": float(ctx.price_ratio),
        "base_scaled": base / 100.0,
        "inventory_ratio": inventory_ratio,
        "wealth_scaled": wealth_ratio,
        "week_fraction": ctx.week_index / max(ctx.n_weeks - 1, 1),
        "history_ratios": np.asarray(ctx.history_ratios, dtype=np.float64),
        "history_mask": np.asarray(ctx.history_mask, dtype=np.float64),
        "prev_week_ratios": np.asarray(ctx.prev_week_ratios, dtype=np.float64),
        "expected_future_max": 0.0 if ctx.expected_future_max is None else ctx.expected_future_max,
    }
    if ctx.obs_mode == "belief":
        if ctx.belief is None:
            raise ValueError(
                "obs_mode='belief' needs a belief provider; pass "
                "TurnipEnv(..., belief_provider=...) (Phase 2: turnip.bayes.filter)"
            )
        belief = np.asarray(ctx.belief, dtype=np.float64)
        if belief.shape != (N_PATTERNS,):
            raise ValueError(f"belief must have shape ({N_PATTERNS},), got {belief.shape}")
        values["belief"] = belief
    if ctx.obs_mode == "pattern_known":
        if ctx.true_pattern is None:
            raise ValueError("obs_mode='pattern_known' needs ctx.true_pattern")
        onehot = np.zeros(N_PATTERNS, dtype=np.float64)
        onehot[int(ctx.true_pattern)] = 1.0
        values["pattern_onehot"] = onehot

    parts: list[np.ndarray] = []
    for block in blocks:
        parts.append(np.atleast_1d(np.asarray(values[block.name], dtype=np.float64)))
    obs = np.concatenate(parts)
    low, high = obs_bounds(ctx.obs_mode, ctx.level)
    return np.clip(obs, low, high).astype(np.float32)


def describe_layout(obs_mode: str, level: str) -> Sequence[tuple[str, slice]]:
    """Ordered ``(name, slice)`` pairs, for documentation and notebooks."""
    return list(obs_layout(obs_mode, level).items())
