"""Joint likelihood of the three small-spike prices that share one peak scale.

After the two ordinary high prices, the generator draws one scale and uses it
three times, in this order::

    R = randfloat(1.4, 2.0)                         # uniform on [1.4, 2.0)
    left  = intceil(randfloat(1.4, R) * base) - 1   # uniform on [1.4, R)
    center = intceil(R * base)                      # the scale itself
    right = intceil(randfloat(1.4, R) * base) - 1   # a fresh uniform on [1.4, R)

The shoulders are conditionally independent given ``R``. They are not
independent of each other, and neither is independent of the center. The
likelihood of a sequence is the integral of the product of the three
conditional probabilities. It is not the product of the three marginals.

``R`` is stored as probability mass on bins of width about 0.0005. The center
likelihood of a bin is the fraction of that bin whose ``intceil`` equals the
observed price. A shoulder likelihood is the average, over the bin, of the
uniform price likelihood on ``[1.4, R)`` with the shoulder shift of ``-1``.
Conditioning multiplies every bin by that average and does not split the bin.
The average itself is exact for a uniform bin; the approximation is treating
the posterior inside a partially compatible bin as still uniform. Narrower
bins make that error smaller.

The two earlier small-spike prices, ``randfloat(0.9, 1.4)``, do not use ``R``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from turnip.bayes.decreasing import DEFAULT_GRID_SPACING
from turnip.bayes.likelihood import _first_reaching, price_fractions
from turnip.price_generator import intceil

PEAK_SCALE_LOW = 1.4
PEAK_SCALE_HIGH = 2.0
_SHOULDER_FLOOR = PEAK_SCALE_LOW
_PREIMAGE_HIGH = 8.0


def _grid_edges(low: float, high: float, spacing: float) -> np.ndarray:
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if high <= low:
        raise ValueError(f"peak-scale interval must have positive length, got {(low, high)}")
    ratio = (high - low) / spacing
    nearest = round(ratio)
    count = (
        max(int(nearest), 1)
        if abs(ratio - nearest) < 1e-8
        else max(int(np.ceil(ratio)), 1)
    )
    return np.linspace(low, high, count + 1)


def _preimage(price: int, base: int) -> tuple[float, float] | None:
    """Return ``[low, high)`` of multipliers whose ``intceil`` equals ``price``."""
    lower = _first_reaching(price, base, 0, 0.0, _PREIMAGE_HIGH)
    if lower is None or intceil(lower * base) != price:
        return None
    upper = _first_reaching(price + 1, base, 0, 0.0, _PREIMAGE_HIGH)
    if upper is None:
        upper = _PREIMAGE_HIGH
    if upper <= lower:
        return None
    return float(lower), float(upper)


def _shoulder_antiderivative(scale: float, lower: float, upper: float) -> float:
    """Integral of ``P(shoulder price | R=r)`` from the shoulder floor up to ``scale``.

    The conditional probability is the share of ``[1.4, r)`` that lands in the
    unshifted preimage ``[lower, upper)``.
    """
    floor = _SHOULDER_FLOOR
    start = max(floor, lower)
    if upper <= start or scale <= start:
        return 0.0
    if start <= floor:
        if scale <= upper:
            return scale - floor
        span = upper - floor
        return span * (1.0 + math.log((scale - floor) / span))
    gap = start - floor
    if scale <= upper:
        return (scale - start) - gap * math.log((scale - floor) / gap)
    reached = (upper - start) - gap * math.log((upper - floor) / gap)
    return reached + (upper - start) * math.log((scale - floor) / (upper - floor))


def _average_shoulder(low: float, high: float, bounds: tuple[float, float] | None) -> float:
    """Mean shoulder likelihood for ``R`` uniform on ``[low, high)``."""
    if bounds is None or high <= low:
        return 0.0
    lower, upper = bounds
    average = (
        _shoulder_antiderivative(high, lower, upper) - _shoulder_antiderivative(low, lower, upper)
    ) / (high - low)
    if average < 0.0:
        return 0.0
    return average


@lru_cache(maxsize=4096)
def _shoulder_factors(price: int, base: int, edges_bytes: bytes) -> np.ndarray:
    """Per-bin shoulder likelihoods. They depend only on the price, base and grid."""
    edges = np.frombuffer(edges_bytes, dtype=np.float64)
    bounds = _preimage(price + 1, base)
    factors = np.array(
        [
            _average_shoulder(float(left), float(right), bounds)
            for left, right in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    factors.flags.writeable = False
    return factors


@dataclass
class SmallSpikePeakDistribution:
    """Probability mass of the shared small-spike scale ``R``."""

    edges: np.ndarray
    mass: np.ndarray
    spacing: float

    def __post_init__(self) -> None:
        if self.edges.ndim != 1 or self.mass.shape != (self.edges.size - 1,):
            raise ValueError("mass must contain one value for each bin")
        if self.spacing <= 0.0:
            raise ValueError(f"spacing must be positive, got {self.spacing}")

    def total_mass(self) -> float:
        return float(self.mass.sum())

    def mean(self) -> float:
        """Mean scale using bin centers. An empty distribution has no mean."""
        total = self.total_mass()
        if total <= 0.0:
            raise ValueError("distribution has no probability mass")
        centers = 0.5 * (self.edges[:-1] + self.edges[1:])
        return float(np.sum(self.mass * centers) / total)

    def _factors(self, price: int, base: int, *, shoulder: bool) -> np.ndarray:
        base = int(base)
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        if not shoulder:
            return price_fractions(int(price), base, self.edges[:-1], self.edges[1:])
        return _shoulder_factors(int(price), base, self.edges.tobytes())

    def _evidence(self, factors: np.ndarray) -> float:
        if self.total_mass() <= 0.0:
            return 0.0
        return float(np.sum(self.mass * factors))

    def likelihood_peak(self, price: int, base: int) -> float:
        """Marginal probability of the center price ``intceil(R * base)``."""
        return self._evidence(self._factors(price, base, shoulder=False))

    def likelihood_shoulder(self, price: int, base: int) -> float:
        """Marginal probability of either shoulder, averaging the shared scale.

        The observed integer is ``intceil(multiplier * base) - 1``. The left
        and right shoulders use this same conditional distribution.
        """
        return self._evidence(self._factors(price, base, shoulder=True))

    def condition_peak(self, price: int, base: int) -> SmallSpikePeakDistribution:
        """Reweight ``R`` by the center price, without normalizing or moving the bins."""
        factors = self._factors(price, base, shoulder=False)
        return self._with_mass(self.mass * factors)

    def condition_shoulder(self, price: int, base: int) -> SmallSpikePeakDistribution:
        """Reweight ``R`` by one shoulder price, without normalizing or moving the bins."""
        factors = self._factors(price, base, shoulder=True)
        return self._with_mass(self.mass * factors)

    def normalize(self) -> SmallSpikePeakDistribution:
        """Divide by the total mass. Zero mass stays zero."""
        total = self.total_mass()
        mass = np.zeros_like(self.mass) if total <= 0.0 else self.mass / total
        return self._with_mass(mass)

    def _with_mass(self, mass: np.ndarray) -> SmallSpikePeakDistribution:
        return SmallSpikePeakDistribution(self.edges.copy(), np.maximum(mass, 0.0), self.spacing)


def small_spike_peak_prior(
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> SmallSpikePeakDistribution:
    """Uniform prior for ``R = randfloat(1.4, 2.0)``."""
    edges = _grid_edges(PEAK_SCALE_LOW, PEAK_SCALE_HIGH, float(spacing))
    widths = np.diff(edges)
    return SmallSpikePeakDistribution(edges, widths / widths.sum(), float(spacing))
