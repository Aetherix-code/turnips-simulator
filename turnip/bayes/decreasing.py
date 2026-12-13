"""Grid filter for one decreasing price phase.

``_decreasing_run`` observes the current multiplier, then subtracts a decrement:

    price = intceil(rate * base)
    rate := rate - fixed - U[0, extra)

The initial multiplier and the decrement depend on the pattern.

- Fluctuating: ``randfloat(0.8, 0.6)`` is uniform on ``(0.6, 0.8]``.
  The decrement is ``0.04 + U[0, 0.06)``, so it lies in ``[0.04, 0.10)``.
- Large spike: ``randfloat(0.9, 0.85)`` is uniform on ``(0.85, 0.9]``.
  The decrement is ``0.03 + U[0, 0.02)``, in ``[0.03, 0.05)``.
- Decreasing: ``0.9 - randfloat(0, 0.05)`` is the same uniform law on
  ``(0.85, 0.9]``, with the same ``[0.03, 0.05)`` decrement.
- Small spike, both decreasing runs: ``randfloat(0.9, 0.4)`` is uniform on
  ``(0.4, 0.9]``, again with the ``[0.03, 0.05)`` decrement.

Endpoints have probability zero, so the grid uses the closed interval of the
same length. Consecutive prices in one phase are not independent: each
observation conditions the current multiplier, and only then does the
decrement produce the next multiplier.

The specification's sentence that convolves before applying the price mask
describes that same handoff between slots. It does not apply a decrement
before the first price of the phase.

The hidden multiplier is stored as probability mass on bins of width about
0.0005. Conditioning reweights those bins by the existing uniform price
likelihood. Propagation is the exact convolution of each uniform bin with the
uniform decrement, rebinned on the shifted grid. Replacing the trapezoidal
density inside a bin by a uniform is the approximation. It is exact for the
initial uniform prior and becomes small as the bins narrow. Mass that the
decrement pushes downward is kept by extending the grid; it is not dropped
at the old boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from turnip.bayes.likelihood import uniform_price_likelihood
from turnip.price_generator import intceil

DEFAULT_GRID_SPACING = 0.0005

FLUCTUATING_RATE_INTERVAL = (0.6, 0.8)
FLUCTUATING_DECREMENT = (0.04, 0.06)
COMMON_DECREMENT = (0.03, 0.02)
LARGE_SPIKE_RATE_INTERVAL = (0.85, 0.9)
DECREASING_RATE_INTERVAL = (0.85, 0.9)
SMALL_SPIKE_RATE_INTERVAL = (0.4, 0.9)


def _grid_edges(low: float, high: float, spacing: float) -> np.ndarray:
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if high <= low:
        raise ValueError(f"rate interval must have positive length, got {(low, high)}")
    ratio = (high - low) / spacing
    nearest = round(ratio)
    count = (
        max(int(nearest), 1)
        if abs(ratio - nearest) < 1e-8
        else max(int(np.ceil(ratio)), 1)
    )
    return np.linspace(low, high, count + 1)


def _price_fraction(price: int, base: int, low: float, high: float) -> float:
    """Share of ``[low, high)`` that ``intceil`` maps to ``price``.

    Nonnegative intervals use ``uniform_price_likelihood``. A bin that reaches
    below zero is split there, because that primitive rejects negative multipliers.
    """
    if high <= low:
        return 0.0
    if low >= 0.0:
        return uniform_price_likelihood(price, base, low, high)
    if high <= 0.0:
        return _signed_price_fraction(price, base, low, high)
    width = high - low
    negative = (0.0 - low) * _signed_price_fraction(price, base, low, 0.0)
    positive = high * uniform_price_likelihood(price, base, 0.0, high)
    return (negative + positive) / width


def _signed_price_fraction(price: int, base: int, low: float, high: float) -> float:
    """Same overlap as ``uniform_price_likelihood``, without its nonnegative check."""

    def reached(multiplier: float, target: int) -> bool:
        return intceil(multiplier * base) >= target

    def first(target: int) -> float | None:
        if not reached(high, target):
            return None
        if reached(low, target):
            return low
        left, right = low, high
        for _ in range(80):
            mid = (left + right) / 2.0
            if reached(mid, target):
                right = mid
            else:
                left = mid
        return right

    lower = first(price)
    if lower is None or intceil(lower * base) != price:
        return 0.0
    upper = first(price + 1)
    if upper is None:
        upper = high
    return max(0.0, upper - lower) / (high - low)


def _decrement_cdf(points: np.ndarray, low: float, high: float, fixed: float, extra: float) -> np.ndarray:
    """CDF of ``U - V`` at ``points``, for ``U`` uniform on ``[low, high)`` and ``V`` uniform on ``[fixed, fixed + extra)``."""
    decrement_low = fixed
    decrement_high = fixed + extra
    width = decrement_high - decrement_low
    shifted_high = high - points
    shifted_low = low - points

    def antiderivative(x: np.ndarray) -> np.ndarray:
        below = x - decrement_low
        middle = (
            (decrement_high * x - 0.5 * x * x)
            - (decrement_high * decrement_low - 0.5 * decrement_low * decrement_low)
        ) / width
        above = 0.5 * width
        return np.where(x <= decrement_low, below, np.where(x <= decrement_high, middle, above))

    cdf = (antiderivative(shifted_high) - antiderivative(shifted_low)) / (high - low)
    cdf = np.clip(cdf, 0.0, 1.0)
    return np.maximum.accumulate(cdf)


@dataclass
class DecreasingRateDistribution:
    """Probability mass of the hidden decreasing multiplier on a numeric grid."""

    edges: np.ndarray
    mass: np.ndarray
    fixed: float
    extra: float
    spacing: float

    def total_mass(self) -> float:
        return float(self.mass.sum())

    def mean(self) -> float:
        """Mean using bin centers. Empty distributions have no mean."""
        total = self.total_mass()
        if total <= 0.0:
            raise ValueError("distribution has no probability mass")
        centers = 0.5 * (self.edges[:-1] + self.edges[1:])
        return float(np.sum(self.mass * centers) / total)

    def likelihood(self, price: int, base: int) -> float:
        """Marginal probability of ``price`` from the current multiplier.

        This reads the current bins. It does not apply the decrement. When the
        mass sums to one, the result is a probability. When every bin misses
        the price, the result is zero.
        """
        base = int(base)
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        if self.total_mass() <= 0.0:
            return 0.0
        evidence = 0.0
        for left, right, weight in zip(self.edges[:-1], self.edges[1:], self.mass, strict=True):
            if weight <= 0.0:
                continue
            evidence += float(weight) * _price_fraction(int(price), base, float(left), float(right))
        return evidence

    def condition(self, price: int, base: int) -> DecreasingRateDistribution:
        """Reweight the current multiplier by the observed price, without normalizing.

        The grid edges stay where they are. An impossible price produces a
        distribution whose mass is identically zero. The decrement is not applied.
        """
        base = int(base)
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        updated = np.zeros_like(self.mass)
        for index, (left, right, weight) in enumerate(
            zip(self.edges[:-1], self.edges[1:], self.mass, strict=True)
        ):
            if weight <= 0.0:
                continue
            updated[index] = float(weight) * _price_fraction(int(price), base, float(left), float(right))
        return DecreasingRateDistribution(
            self.edges.copy(),
            np.maximum(updated, 0.0),
            self.fixed,
            self.extra,
            self.spacing,
        )

    def propagate(self) -> DecreasingRateDistribution:
        """Replace the multiplier by ``rate - fixed - U[0, extra)``.

        The new grid covers every value this decrement can reach, including
        values below the previous lower edge. No price is observed here.
        """
        if self.extra <= 0.0:
            raise ValueError(f"extra decrement width must be positive, got {self.extra}")
        if self.fixed < 0.0:
            raise ValueError(f"fixed decrement must be nonnegative, got {self.fixed}")
        new_low = float(self.edges[0] - (self.fixed + self.extra))
        new_high = float(self.edges[-1] - self.fixed)
        edges = _grid_edges(new_low, new_high, self.spacing)
        updated = np.zeros(edges.size - 1)
        for left, right, weight in zip(self.edges[:-1], self.edges[1:], self.mass, strict=True):
            if weight <= 0.0:
                continue
            cdf = _decrement_cdf(edges, float(left), float(right), self.fixed, self.extra)
            piece = np.maximum(np.diff(cdf), 0.0)
            piece_total = float(piece.sum())
            if piece_total <= 0.0:
                continue
            # A covering grid loses only roundoff. A short grid must not be
            # scaled back up to the full source mass.
            if piece_total >= 1.0 - 1e-8:
                piece = piece * (float(weight) / piece_total)
            else:
                piece = piece * float(weight)
            updated += piece
        return DecreasingRateDistribution(
            edges,
            np.maximum(updated, 0.0),
            self.fixed,
            self.extra,
            self.spacing,
        )

    def normalize(self) -> DecreasingRateDistribution:
        """Divide by the total mass. A zero-mass distribution stays zero."""
        total = self.total_mass()
        mass = np.zeros_like(self.mass) if total <= 0.0 else self.mass / total
        return DecreasingRateDistribution(
            self.edges.copy(),
            mass,
            self.fixed,
            self.extra,
            self.spacing,
        )


def initial_decreasing_distribution(
    low: float,
    high: float,
    fixed: float,
    extra: float,
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> DecreasingRateDistribution:
    """Uniform probability on ``[low, high]``, binned at about ``spacing``."""
    edges = _grid_edges(float(low), float(high), float(spacing))
    widths = np.diff(edges)
    mass = widths / widths.sum()
    return DecreasingRateDistribution(edges, mass, float(fixed), float(extra), float(spacing))


def fluctuating_decreasing_prior(
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> DecreasingRateDistribution:
    """Initial law of one fluctuating decreasing run."""
    low, high = FLUCTUATING_RATE_INTERVAL
    fixed, extra = FLUCTUATING_DECREMENT
    return initial_decreasing_distribution(low, high, fixed, extra, spacing=spacing)


def large_spike_decreasing_prior(
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> DecreasingRateDistribution:
    """Initial law of the large-spike decreasing run."""
    low, high = LARGE_SPIKE_RATE_INTERVAL
    fixed, extra = COMMON_DECREMENT
    return initial_decreasing_distribution(low, high, fixed, extra, spacing=spacing)


def decreasing_pattern_prior(
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> DecreasingRateDistribution:
    """Initial law of the constantly decreasing pattern."""
    low, high = DECREASING_RATE_INTERVAL
    fixed, extra = COMMON_DECREMENT
    return initial_decreasing_distribution(low, high, fixed, extra, spacing=spacing)


def small_spike_decreasing_prior(
    *,
    spacing: float = DEFAULT_GRID_SPACING,
) -> DecreasingRateDistribution:
    """Initial law of either small-spike decreasing run."""
    low, high = SMALL_SPIKE_RATE_INTERVAL
    fixed, extra = COMMON_DECREMENT
    return initial_decreasing_distribution(low, high, fixed, extra, spacing=spacing)
