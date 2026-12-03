"""Turnip price generator, matched to the reverse-engineered game code.

The algorithm follows Ninji's reverse engineering as written out by Treeki in
``TurnipPrices::calculate()`` (https://gist.github.com/Treeki/85be14d297c80c8b3c0a76375743325b)
and the pattern documentation of mcpower (https://mcpower.github.io/turnips/info).

Conventions
-----------
* Four hidden patterns, numbered exactly like the reference code:
  0 = fluctuating (two dips), 1 = large spike, 2 = constantly decreasing,
  3 = small spike.
* A week has 12 selling slots, ``slot = 0`` is Monday AM and ``slot = 11`` is
  Saturday PM.
* ``base`` is Sunday's buying price (Daisy Mae), drawn uniformly from 90..110.
  It is also the base of every selling price of that week.
* Weekly pattern transitions follow ``PATTERN_TRANSITION`` (rows = previous
  pattern, columns = next pattern).

Everything here is pure: the only source of randomness is an explicit
``numpy.random.Generator`` passed in by the caller. There is no global RNG.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

PATTERN_FLUCTUATING = 0
PATTERN_LARGE_SPIKE = 1
PATTERN_DECREASING = 2
PATTERN_SMALL_SPIKE = 3
N_PATTERNS = 4

PATTERN_NAMES: tuple[str, ...] = ("fluctuating", "large_spike", "decreasing", "small_spike")

#: ``P[previous_pattern, next_pattern]``, from the decoded game code.
PATTERN_TRANSITION: np.ndarray = np.array(
    [
        [0.20, 0.30, 0.15, 0.35],
        [0.50, 0.05, 0.20, 0.25],
        [0.25, 0.45, 0.05, 0.25],
        [0.45, 0.25, 0.15, 0.15],
    ],
    dtype=np.float64,
)

N_SLOTS = 12
"""Number of selling slots in a week (Monday AM .. Saturday PM)."""

BASE_MIN = 90
"""Smallest Sunday buying price (inclusive)."""

BASE_MAX_EXCLUSIVE = 111
"""Upper bound (exclusive) of the Sunday buying price."""

_F32 = np.float32


# --------------------------------------------------------------------------- #
# Small numeric helpers of the original code
# --------------------------------------------------------------------------- #


def intceil(value: float) -> int:
    """Round a multiplier up, exactly like the game's ``npcPrice`` conversion.

    The game adds ``0.99999`` in ``float32`` and truncates, so a price is
    ``int(float32(multiplier * base) + float32(0.99999))``.
    """
    return int(_F32(value) + _F32(0.99999))


def randfloat(rng: np.random.Generator, a: float, b: float) -> float:
    """Uniform draw ``a + (b - a) * U[0, 1)``.

    Note that ``a > b`` is legal and intentional in the game code: it yields a
    value in ``(b, a]`` (e.g. ``randfloat(rng, 0.8, 0.6)`` gives ``(0.6, 0.8]``).
    """
    return a + (b - a) * float(rng.random())


# --------------------------------------------------------------------------- #
# A single simulated week
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class Week:
    """One simulated week: hidden pattern, Sunday base price, and 12 sell prices."""

    pattern: int
    base: int
    prices: np.ndarray  # shape (12,), dtype int64

    def __post_init__(self) -> None:
        prices = np.asarray(self.prices, dtype=np.int64)
        if prices.shape != (N_SLOTS,):
            raise ValueError(f"a week must have {N_SLOTS} prices, got shape {prices.shape}")
        object.__setattr__(self, "prices", prices)

    # -- convenience ------------------------------------------------------- #
    @property
    def pattern_name(self) -> str:
        """Human-readable name of the hidden pattern."""
        return PATTERN_NAMES[self.pattern]

    @property
    def ratios(self) -> np.ndarray:
        """Selling price divided by the week's base price, for each slot."""
        return self.prices / float(self.base)

    @property
    def max_price(self) -> int:
        """Highest selling price of the week (hindsight bound target)."""
        return int(self.prices.max())

    @property
    def best_slot(self) -> int:
        """First slot reaching the highest price (ties broken towards Monday)."""
        return int(np.argmax(self.prices))

    def __len__(self) -> int:
        return N_SLOTS

    def to_dict(self) -> dict[str, object]:
        """Plain-python view, handy for logging and tests."""
        return {
            "pattern": int(self.pattern),
            "pattern_name": self.pattern_name,
            "base": int(self.base),
            "prices": self.prices.tolist(),
        }


# --------------------------------------------------------------------------- #
# The generator
# --------------------------------------------------------------------------- #


def _decreasing_run(
    rng: np.random.Generator,
    prices: list[int],
    base: int,
    rate: float,
    n: int,
    fixed: float,
    extra: float,
) -> None:
    """Append ``n`` prices of a decreasing phase and update ``rate`` in place.

    ``rate`` decreases by ``fixed`` plus a fresh ``U(0, extra)`` draw after every
    slot. The initial ``rate`` is drawn by the caller, once per decreasing phase.
    """
    for _ in range(n):
        prices.append(intceil(rate * base))
        rate -= fixed
        rate -= randfloat(rng, 0.0, extra)


def gen_week(rng: np.random.Generator, prev_pattern: int) -> Week:
    """Sample one week.

    Parameters
    ----------
    rng
        Explicit random generator (no global state is touched).
    prev_pattern
        Pattern of the previous week; it only affects the transition
        probabilities, not this week's price shape.

    Returns
    -------
    Week
        The hidden pattern, the Sunday base price, and the 12 selling prices.
    """
    prev_pattern = int(prev_pattern)
    if not 0 <= prev_pattern < N_PATTERNS:
        raise ValueError(f"prev_pattern must be in 0..3, got {prev_pattern}")

    pattern = int(rng.choice(N_PATTERNS, p=PATTERN_TRANSITION[prev_pattern]))
    base = int(rng.integers(BASE_MIN, BASE_MAX_EXCLUSIVE))
    prices: list[int] = []

    if pattern == PATTERN_FLUCTUATING:
        # high, decreasing, high, decreasing, high
        dec1 = 3 if rng.random() < 0.5 else 2
        dec2 = 5 - dec1
        hi1 = int(rng.integers(0, 7))
        hi23 = 7 - hi1
        hi3 = int(rng.integers(0, hi23))
        hi2 = hi23 - hi3
        for kind, n in (("hi", hi1), ("dec", dec1), ("hi", hi2), ("dec", dec2), ("hi", hi3)):
            if kind == "hi":
                prices.extend(intceil(randfloat(rng, 0.9, 1.4) * base) for _ in range(n))
            else:
                # The rate is re-drawn at the start of each decreasing phase.
                _decreasing_run(rng, prices, base, randfloat(rng, 0.8, 0.6), n, 0.04, 0.06)

    elif pattern == PATTERN_LARGE_SPIKE:
        # decreasing, spike, low
        k = int(rng.integers(1, 8))
        _decreasing_run(rng, prices, base, randfloat(rng, 0.9, 0.85), k, 0.03, 0.02)
        for low, high in ((0.9, 1.4), (1.4, 2.0), (2.0, 6.0), (1.4, 2.0), (0.9, 1.4)):
            prices.append(intceil(randfloat(rng, low, high) * base))
        prices.extend(
            intceil(randfloat(rng, 0.4, 0.9) * base) for _ in range(N_SLOTS - len(prices))
        )

    elif pattern == PATTERN_DECREASING:
        _decreasing_run(rng, prices, base, 0.9 - randfloat(rng, 0.0, 0.05), N_SLOTS, 0.03, 0.02)

    else:  # PATTERN_SMALL_SPIKE: decreasing, small spike, decreasing
        k = int(rng.integers(0, 8))
        _decreasing_run(rng, prices, base, randfloat(rng, 0.9, 0.4), k, 0.03, 0.02)
        prices.extend(intceil(randfloat(rng, 0.9, 1.4) * base) for _ in range(2))
        peak_scale = randfloat(rng, 1.4, 2.0)
        prices.append(intceil(randfloat(rng, 1.4, peak_scale) * base) - 1)
        prices.append(intceil(peak_scale * base))
        prices.append(intceil(randfloat(rng, 1.4, peak_scale) * base) - 1)
        if len(prices) < N_SLOTS:
            _decreasing_run(
                rng, prices, base, randfloat(rng, 0.9, 0.4), N_SLOTS - len(prices), 0.03, 0.02
            )

    if len(prices) != N_SLOTS:  # pragma: no cover - internal invariant
        raise AssertionError(f"internal error: generated {len(prices)} prices instead of 12")

    return Week(pattern=pattern, base=base, prices=np.asarray(prices, dtype=np.int64))


def stationary_distribution(
    matrix: np.ndarray = PATTERN_TRANSITION,
    *,
    tol: float = 1e-15,
    max_iter: int = 100_000,
) -> np.ndarray:
    """Stationary distribution of a row-stochastic matrix (power iteration).

    The reference value for ``PATTERN_TRANSITION`` is approximately
    ``[0.3463, 0.2474, 0.1476, 0.2588]``.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    dist = np.full(matrix.shape[0], 1.0 / matrix.shape[0])
    for _ in range(max_iter):
        new = dist @ matrix
        if np.max(np.abs(new - dist)) < tol:
            return new / new.sum()
        dist = new
    raise RuntimeError("power iteration did not converge")  # pragma: no cover


#: Prior over the first week's pattern (the game draws it from the stationary law).
INITIAL_PATTERN_DISTRIBUTION: np.ndarray = stationary_distribution()


def sample_initial_pattern(rng: np.random.Generator) -> int:
    """Sample the pattern that "precedes" the first simulated week."""
    return int(rng.choice(N_PATTERNS, p=INITIAL_PATTERN_DISTRIBUTION))


def generate_weeks(
    rng: np.random.Generator,
    n_weeks: int,
    prev_pattern: int | None = None,
) -> list[Week]:
    """Sample a chain of consecutive weeks (each pattern conditions on the previous)."""
    if prev_pattern is None:
        prev_pattern = sample_initial_pattern(rng)
    weeks: list[Week] = []
    for _ in range(int(n_weeks)):
        week = gen_week(rng, prev_pattern)
        weeks.append(week)
        prev_pattern = week.pattern
    return weeks


class PriceGenerator:
    """Stateful stream of weeks, for ad-hoc simulation and demos.

    The environment does not use this class (it draws weeks from its own
    generator so that a fixed evaluation set can be replayed), but it is handy
    for quick scripts and for the reference-value checks.

    Examples
    --------
    >>> gen = PriceGenerator(seed=7)
    >>> week = gen.next_week()
    >>> len(week.prices)
    12
    """

    def __init__(self, seed: int | None = None, prev_pattern: int | None = None) -> None:
        self.reset(seed=seed, prev_pattern=prev_pattern)

    def reset(self, seed: int | None = None, prev_pattern: int | None = None) -> None:
        """Restart the stream; ``seed=None`` gives an independent random stream."""
        self._rng = np.random.default_rng(seed)
        self._prev_pattern = (
            sample_initial_pattern(self._rng) if prev_pattern is None else int(prev_pattern)
        )
        self._n_generated = 0

    @property
    def rng(self) -> np.random.Generator:
        """The underlying generator (exposed for advanced use and tests)."""
        return self._rng

    @property
    def prev_pattern(self) -> int:
        """Pattern of the most recently generated week."""
        return self._prev_pattern

    @property
    def n_generated(self) -> int:
        """Number of weeks generated since the last reset."""
        return self._n_generated

    def next_week(self) -> Week:
        """Generate the next week of the chain."""
        week = gen_week(self._rng, self._prev_pattern)
        self._prev_pattern = week.pattern
        self._n_generated += 1
        return week

    def weeks(self, n: int) -> list[Week]:
        """Generate ``n`` consecutive weeks."""
        return [self.next_week() for _ in range(int(n))]


def weeks_to_arrays(weeks: Sequence[Week]) -> dict[str, np.ndarray]:
    """Stack a sequence of weeks into the arrays used by :mod:`turnip.eval_sets`."""
    return {
        "patterns": np.array([w.pattern for w in weeks], dtype=np.int64),
        "bases": np.array([w.base for w in weeks], dtype=np.int64),
        "prices": np.stack([w.prices for w in weeks]).astype(np.int64),
    }


def iter_weeks(arrays: dict[str, np.ndarray]) -> Iterable[Week]:
    """Inverse of :func:`weeks_to_arrays`."""
    for pattern, base, prices in zip(
        arrays["patterns"], arrays["bases"], arrays["prices"], strict=True
    ):
        yield Week(pattern=int(pattern), base=int(base), prices=prices)
