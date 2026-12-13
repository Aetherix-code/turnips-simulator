"""The 72 discrete phase configurations and the priors induced by the generator.

``gen_week`` first draws a pattern from ``PATTERN_TRANSITION``, then draws the
discrete phase lengths below. Sunday's base price and every decreasing rate
stay continuous, so they are not part of a configuration.

Pattern 0 (fluctuating), 56 configurations. The draws are nested, so these
configurations are not equally likely:

- ``dec1`` is 3 when ``U[0, 1) < 0.5`` and 2 otherwise, so each has probability 1/2.
  ``dec2 = 5 - dec1``.
- ``hi1`` is uniform on ``0..6`` (``integers(0, 7)``), probability 1/7.
- ``hi23 = 7 - hi1`` and ``hi3`` is uniform on ``0 .. hi23 - 1``.
  ``hi2 = hi23 - hi3`` is therefore at least 1.

The conditional probability is ``(1/2) * (1/7) * (1 / (7 - hi1))``.

Pattern 1 (large spike) draws ``k`` uniformly from ``1..7`` (``integers(1, 8)``).
Each of the 7 configurations has conditional probability 1/7. The week is
``k`` decreasing slots, 5 spike slots, then ``7 - k`` low slots.

Pattern 2 (decreasing) has one phase structure: 12 decreasing slots,
conditional probability 1.

Pattern 3 (small spike) draws ``k`` uniformly from ``0..7`` (``integers(0, 8)``).
Each of the 8 configurations has conditional probability 1/8. The week is
``k`` decreasing slots, 5 spike slots, then ``7 - k`` decreasing slots.

The pattern prior is the existing stationary distribution for the first week,
or a previous pattern distribution multiplied by ``PATTERN_TRANSITION``.
A configuration prior is that pattern probability times the conditional
probability above.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from turnip.price_generator import (
    INITIAL_PATTERN_DISTRIBUTION,
    N_PATTERNS,
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_FLUCTUATING,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
    PATTERN_TRANSITION,
)

HIGH = "high"
DECREASING = "decreasing"
SPIKE = "spike"
LOW = "low"

_SPIKE_LENGTH = 5
_PROBABILITY_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class Phase:
    """One positive-length run of the same slot type."""

    kind: str
    length: int


@dataclass(frozen=True, slots=True)
class MarketConfiguration:
    """One discrete phase structure and its probability given the pattern.

    ``parameters`` identifies the generator draw: ``(dec1, hi1, hi3)`` for a
    fluctuating week, ``(k,)`` for either spike pattern, and ``()`` for the
    single decreasing week. ``conditional_prior`` is the probability of this
    draw given the pattern, not given the previous week.
    """

    pattern: int
    parameters: tuple[int, ...]
    phases: tuple[Phase, ...]
    conditional_prior: float

    @property
    def slot_types(self) -> tuple[str, ...]:
        """The type of each of the 12 selling slots, Monday AM through Saturday PM."""
        slots: list[str] = []
        for phase in self.phases:
            slots.extend((phase.kind,) * phase.length)
        return tuple(slots)


def _phases(parts: Sequence[tuple[str, int]]) -> tuple[Phase, ...]:
    """Drop empty runs. A length of zero is a draw the generator can make, but it occupies no slot."""
    phases = tuple(Phase(kind, length) for kind, length in parts if length > 0)
    covered = sum(phase.length for phase in phases)
    if covered != N_SLOTS:
        raise ValueError(f"a configuration must cover {N_SLOTS} selling slots, got {covered}")
    return phases


def _fluctuating(dec1: int, hi1: int, hi3: int) -> MarketConfiguration:
    hi23 = 7 - hi1
    hi2 = hi23 - hi3
    dec2 = 5 - dec1
    prior = 0.5 * (1.0 / 7.0) * (1.0 / hi23)
    return MarketConfiguration(
        pattern=PATTERN_FLUCTUATING,
        parameters=(dec1, hi1, hi3),
        phases=_phases(
            (
                (HIGH, hi1),
                (DECREASING, dec1),
                (HIGH, hi2),
                (DECREASING, dec2),
                (HIGH, hi3),
            )
        ),
        conditional_prior=prior,
    )


def _large_spike(k: int) -> MarketConfiguration:
    return MarketConfiguration(
        pattern=PATTERN_LARGE_SPIKE,
        parameters=(k,),
        phases=_phases(((DECREASING, k), (SPIKE, _SPIKE_LENGTH), (LOW, 7 - k))),
        conditional_prior=1.0 / 7.0,
    )


def _decreasing() -> MarketConfiguration:
    return MarketConfiguration(
        pattern=PATTERN_DECREASING,
        parameters=(),
        phases=_phases(((DECREASING, N_SLOTS),)),
        conditional_prior=1.0,
    )


def _small_spike(k: int) -> MarketConfiguration:
    return MarketConfiguration(
        pattern=PATTERN_SMALL_SPIKE,
        parameters=(k,),
        phases=_phases(((DECREASING, k), (SPIKE, _SPIKE_LENGTH), (DECREASING, 7 - k))),
        conditional_prior=1.0 / 8.0,
    )


def _enumerate() -> tuple[MarketConfiguration, ...]:
    """Follow the discrete branches of ``gen_week``, in draw order."""
    fluctuating = [
        _fluctuating(dec1, hi1, hi3)
        for dec1 in (3, 2)
        for hi1 in range(7)
        for hi3 in range(7 - hi1)
    ]
    large_spike = [_large_spike(k) for k in range(1, 8)]
    small_spike = [_small_spike(k) for k in range(8)]
    return tuple([*fluctuating, *large_spike, _decreasing(), *small_spike])


ALL_CONFIGURATIONS: tuple[MarketConfiguration, ...] = _enumerate()


def configurations() -> tuple[MarketConfiguration, ...]:
    """All 72 configurations, grouped by pattern 0, 1, 2, then 3."""
    return ALL_CONFIGURATIONS


def _pattern_prior(probabilities: np.ndarray) -> np.ndarray:
    belief = np.asarray(probabilities, dtype=np.float64)
    if belief.shape != (N_PATTERNS,):
        raise ValueError(f"a pattern distribution must have shape {(N_PATTERNS,)}, got {belief.shape}")
    if np.any(belief < 0) or not np.isclose(float(belief.sum()), 1.0, atol=_PROBABILITY_TOLERANCE):
        raise ValueError("a pattern distribution must be nonnegative and sum to one")
    return belief


def initial_pattern_prior() -> np.ndarray:
    """Stationary distribution used as the pattern that precedes the first week."""
    return np.array(INITIAL_PATTERN_DISTRIBUTION, copy=True)


def conditional_configuration_prior(pattern: int) -> np.ndarray:
    """Probabilities of one pattern's configurations, in enumeration order."""
    pattern = int(pattern)
    if not 0 <= pattern < N_PATTERNS:
        raise ValueError(f"pattern must be in 0..3, got {pattern}")
    return np.array(
        [item.conditional_prior for item in ALL_CONFIGURATIONS if item.pattern == pattern],
        dtype=np.float64,
    )


def configuration_prior(pattern_probabilities: np.ndarray) -> np.ndarray:
    """Map a distribution over the four patterns to a distribution over all 72 configurations."""
    belief = _pattern_prior(pattern_probabilities)
    return np.array(
        [float(belief[item.pattern]) * item.conditional_prior for item in ALL_CONFIGURATIONS],
        dtype=np.float64,
    )


def initial_configuration_prior() -> np.ndarray:
    """Configuration probabilities for a week whose previous pattern is unknown."""
    return configuration_prior(initial_pattern_prior())


def propagate_pattern_prior(previous: np.ndarray) -> np.ndarray:
    """Push a distribution over the previous pattern through ``PATTERN_TRANSITION``.

    A one-hot previous pattern returns that row of the matrix. This does not
    read a hidden pattern from a simulated week.
    """
    belief = _pattern_prior(previous)
    return belief @ PATTERN_TRANSITION
