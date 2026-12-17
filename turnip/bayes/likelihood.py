"""Likelihood of one integer price drawn from a uniform multiplier.

The specification's real-arithmetic reading of ``intceil`` says that an
observed price ``q`` comes from multipliers

    m in [(q - 0.99999) / base, (q + 0.00001) / base).

Those intervals tile the positive line, and their overlap with a uniform
support is the likelihood the specification describes.

The generator does not evaluate that expression in real arithmetic. It
computes ``int(float32(m * base) + float32(0.99999))``. ``float32(0.99999)``
is ``0.9999899864196777``, slightly below the decimal written in the
specification. When ``m * base`` is just below an integer, the float32 sum
can round up to the next integer. The generator then emits ``q + 1`` for a
multiplier that the specification interval still assigns to ``q``.

One measured example is base 100 and ``m = 3.2`` (product 320). The
specification interval for price 320 contains 3.2, while ``intceil`` returns
321. The multipliers where the two disagree form a sliver about ``2.5e-7``
wide. On a support of width 0.5, moving that sliver from one price to the
next changes each price's probability by much less than ``1e-6``.

``uniform_price_likelihood`` follows the generator: it measures the set of
multipliers for which ``intceil`` actually returns the price. The
specification interval is available separately so the difference stays
visible. Small-spike shoulders store ``intceil(m * base) - 1``. Passing
``shift=-1`` applies that integer shift and nothing else; it does not model
the shared peak-scale draw.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from turnip.price_generator import intceil

_SPEC_BELOW = 0.99999
_SPEC_ABOVE = 0.00001
_SEARCH_STEPS = 80
_SEARCH_LIMIT = 16.0


def spec_multiplier_interval(price: int, base: int, *, shift: int = 0) -> tuple[float, float]:
    """Return the specification interval ``[low, high)`` for this observed price.

    ``shift`` is added after ``intceil``. A small-spike shoulder uses
    ``shift=-1``, so the interval is the one for integer ``price + 1``.
    That moves the multiplier interval by ``1 / base``, which is the
    specification's one-price shift. It is not a shift of the multiplier by 1.
    """
    base = int(base)
    if base <= 0:
        raise ValueError(f"base must be positive, got {base}")
    unshifted = int(price) - int(shift)
    return ((unshifted - _SPEC_BELOW) / base, (unshifted + _SPEC_ABOVE) / base)


@cache
def price_threshold(price: int, base: int) -> float:
    """Smallest multiplier whose ``intceil(m * base)`` is at least ``price``.

    ``intceil`` never decreases in ``m``, so this one number per price and base
    bounds every interval. It is searched once and cached.
    """

    def reached(multiplier: float) -> bool:
        return intceil(multiplier * base) >= price

    left, right = -_SEARCH_LIMIT, _SEARCH_LIMIT
    if not reached(right):
        return float("inf")
    if reached(left):
        return left
    for _ in range(_SEARCH_STEPS):
        mid = (left + right) / 2.0
        if reached(mid):
            right = mid
        else:
            left = mid
    return right


def _first_reaching(price: int, base: int, shift: int, low: float, high: float) -> float | None:
    """Smallest ``m`` in ``[low, high]`` whose generated price is at least ``price``."""
    threshold = price_threshold(price - shift, base)
    if threshold > high:
        return None
    return max(low, threshold)


def price_fractions(price: int, base: int, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    """Share of each ``[low, high)`` bin that ``intceil`` maps to ``price``."""
    lower = np.maximum(lows, price_threshold(int(price), int(base)))
    upper = np.minimum(highs, price_threshold(int(price) + 1, int(base)))
    widths = highs - lows
    overlap = np.maximum(upper - lower, 0.0)
    return np.divide(overlap, widths, out=np.zeros_like(widths), where=widths > 0.0)


def uniform_price_likelihood(
    price: int,
    base: int,
    low: float,
    high: float,
    *,
    shift: int = 0,
) -> float:
    """Probability that a uniform multiplier produces this integer price.

    ``m`` is uniform between ``low`` and ``high``, in either order. Endpoints
    have probability zero, so this matches both orientations of ``randfloat``.
    The generated price is ``intceil(m * base) + shift``. The result is the
    length of the multipliers inside the support that the generator maps to
    ``price``, divided by the support length.
    """
    price = int(price)
    base = int(base)
    shift = int(shift)
    if base <= 0:
        raise ValueError(f"base must be positive, got {base}")
    start, end = (float(low), float(high)) if low <= high else (float(high), float(low))
    width = end - start
    if width <= 0.0:
        raise ValueError("multiplier interval must have positive length")
    if start < 0.0:
        raise ValueError("multiplier interval must be nonnegative")

    lower = _first_reaching(price, base, shift, start, end)
    if lower is None or intceil(lower * base) + shift != price:
        return 0.0
    upper = _first_reaching(price + 1, base, shift, start, end)
    if upper is None:
        upper = end
    return max(0.0, upper - lower) / width
