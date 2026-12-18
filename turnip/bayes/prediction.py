"""Conditional samples of the selling prices that have not been observed yet.

``sample_futures`` draws a configuration from the filter's current posterior,
then draws only the remaining slots from that configuration. It does not
generate a fresh week and overwrite the observed prefix, and it does not read
a hidden pattern id or any price the filter has not been shown.

A decreasing latent left by the filter is the rate of the next unobserved
slot whenever that phase continues. The filter conditions on the last price
and then applies the decrement, so the sampler uses the stored grid as the
current rate. It does not decrement once more before the first future price.
Later slots in the same sampled path subtract ``fixed + U[0, extra)`` after
each price, which is the generator's order. A later decreasing phase draws a
new rate from that pattern's initial distribution.

The three small-spike prices that share a peak scale use one draw of ``R``.
Each shoulder then draws its own multiplier on ``[1.4, R)``. The center is
``intceil(R * base)``. The two earlier spike slots stay independent of ``R``,
and the decreasing run after the spike draws a new rate.

Integer prices use ``intceil`` and ``randfloat`` from the generator.

Edge cases:

- No selling observation yet. All 12 slots are sampled from the prior. Every
  phase starts from its initial latent distribution.
- A proper prefix. The result has one column per remaining slot, starting at
  ``filter.next_slot``.
- No remaining slots. The sample array has shape ``(n_trajectories, 0)``.
  Expected prices has length 0. The expected maximum and its standard
  deviation are ``None``, because an empty trajectory has no maximum.
- A zero posterior. ``ValueError``. The sampler does not replace it with a
  uniform distribution, and it does not change the filter. This includes an
  impossible week that has already consumed every slot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from turnip.bayes.configurations import (
    DECREASING,
    HIGH,
    LOW,
    SPIKE,
    MarketConfiguration,
    configurations,
)
from turnip.bayes.decreasing import DecreasingRateDistribution
from turnip.bayes.filter import (
    _DECREASING_PRIOR,
    _HIGH_INTERVAL,
    _LARGE_SPIKE_BANDS,
    _LOW_INTERVAL,
    BayesianFilter,
    LatentView,
    _locate,
)
from turnip.bayes.small_spike import (
    PEAK_SCALE_LOW,
    SmallSpikePeakDistribution,
    small_spike_peak_prior,
)
from turnip.price_generator import (
    N_SLOTS,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
    intceil,
    randfloat,
)


@dataclass(frozen=True, slots=True)
class FutureForecast:
    """Monte Carlo summary of the unobserved selling slots.

    ``expected_maximum`` is the mean of the per-trajectory maxima. It is not
    the maximum of ``expected_prices``. Both maximum fields are ``None`` when
    no selling slot remains.
    """

    samples: np.ndarray
    expected_prices: np.ndarray
    expected_maximum: float | None
    maximum_std: float | None


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _as_samples(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples)
    if array.ndim != 2:
        raise ValueError(f"samples must have shape (n_trajectories, n_slots), got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError("at least one trajectory is required")
    return array


def _sample_bin(rng: np.random.Generator, edges: np.ndarray, mass: np.ndarray) -> float:
    total = float(mass.sum())
    if total <= 0.0:
        raise ValueError("distribution has no probability mass")
    # The same draw as ``rng.choice(mass.size, p=...)`` without its input checks.
    cdf = (np.maximum(mass, 0.0) / total).cumsum()
    cdf /= cdf[-1]
    index = int(cdf.searchsorted(rng.random(), side="right"))
    low = float(edges[index])
    high = float(edges[index + 1])
    return low + (high - low) * float(rng.random())


def _rate_for_phase(
    rng: np.random.Generator,
    view: LatentView | None,
    phase_index: int,
    pattern: int,
    spacing: float,
) -> tuple[float, float, float]:
    dist: DecreasingRateDistribution
    if view is not None and view.phase_index == phase_index and view.decreasing is not None:
        dist = view.decreasing
    else:
        dist = _DECREASING_PRIOR[pattern](spacing=spacing)
    return _sample_bin(rng, dist.edges, dist.mass), dist.fixed, dist.extra


def _scale_for_phase(
    rng: np.random.Generator,
    view: LatentView | None,
    phase_index: int,
    spacing: float,
) -> float:
    dist: SmallSpikePeakDistribution
    if view is not None and view.phase_index == phase_index and view.peak is not None:
        dist = view.peak
    else:
        dist = small_spike_peak_prior(spacing=spacing)
    return _sample_bin(rng, dist.edges, dist.mass)


def _one_trajectory(
    rng: np.random.Generator,
    config: MarketConfiguration,
    base: int,
    spacing: float,
    start: int,
    view: LatentView | None,
) -> np.ndarray:
    prices = np.empty(N_SLOTS - start, dtype=np.int64)
    rate: float | None = None
    rate_phase: int | None = None
    fixed = 0.0
    extra = 0.0
    scale: float | None = None
    scale_phase: int | None = None
    for slot in range(start, N_SLOTS):
        phase_index, phase, offset = _locate(config, slot)
        column = slot - start
        if phase.kind == HIGH:
            prices[column] = intceil(randfloat(rng, *_HIGH_INTERVAL) * base)
        elif phase.kind == LOW:
            prices[column] = intceil(randfloat(rng, *_LOW_INTERVAL) * base)
        elif phase.kind == SPIKE and config.pattern == PATTERN_LARGE_SPIKE:
            low, high = _LARGE_SPIKE_BANDS[offset]
            prices[column] = intceil(randfloat(rng, low, high) * base)
        elif phase.kind == SPIKE and config.pattern == PATTERN_SMALL_SPIKE:
            if offset < 2:
                prices[column] = intceil(randfloat(rng, *_HIGH_INTERVAL) * base)
            else:
                if scale is None or scale_phase != phase_index:
                    scale = _scale_for_phase(rng, view, phase_index, spacing)
                    scale_phase = phase_index
                if offset == 3:
                    prices[column] = intceil(scale * base)
                else:
                    prices[column] = intceil(randfloat(rng, PEAK_SCALE_LOW, scale) * base) - 1
        elif phase.kind == DECREASING:
            if rate is None or rate_phase != phase_index:
                rate, fixed, extra = _rate_for_phase(rng, view, phase_index, config.pattern, spacing)
                rate_phase = phase_index
            prices[column] = intceil(rate * base)
            rate -= fixed
            rate -= randfloat(rng, 0.0, extra)
        else:
            raise RuntimeError(f"unmapped slot type {phase.kind} on pattern {config.pattern}")
        if phase.kind != DECREASING:
            rate = None
            rate_phase = None
        if phase.kind != SPIKE:
            scale = None
            scale_phase = None
    return prices


def sample_futures(
    filter: BayesianFilter,
    n_trajectories: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Sample the unobserved selling slots. Shape is ``(n_trajectories, n_remaining)``.

    ``rng`` may be a ``Generator`` or an integer seed. The observed prefix
    stays in the filter; this function only reads it.
    """
    count = int(n_trajectories)
    if isinstance(n_trajectories, bool) or not isinstance(n_trajectories, (int, np.integer)):
        raise ValueError("n_trajectories must be an integer")
    if count < 1:
        raise ValueError(f"n_trajectories must be positive, got {count}")
    weights = filter.configuration_posterior()
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError(
            "the posterior has no probability mass, so futures are not sampled; "
            "a zero posterior is not replaced by a uniform distribution"
        )
    remaining = N_SLOTS - filter.next_slot
    if remaining <= 0:
        return np.zeros((count, 0), dtype=np.int64)

    generator = _as_rng(rng)
    views = filter.latent_views()
    configs = configurations()
    chosen = generator.choice(len(weights), size=count, p=weights / total)
    samples = np.empty((count, remaining), dtype=np.int64)
    for index, config_index in enumerate(chosen):
        samples[index] = _one_trajectory(
            generator,
            configs[int(config_index)],
            filter.base,
            filter.spacing,
            filter.next_slot,
            views[int(config_index)],
        )
    return samples


def expected_remaining_prices(samples: np.ndarray) -> np.ndarray:
    """Mean sampled price of each remaining slot, in slot order."""
    array = _as_samples(samples)
    if array.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    return array.astype(np.float64).mean(axis=0)


def expected_maximum(samples: np.ndarray) -> float | None:
    """Mean of the maximum inside each trajectory.

    Returns ``None`` when the trajectories have no remaining slots. This is
    not the largest entry of the per-slot means.
    """
    array = _as_samples(samples)
    if array.shape[1] == 0:
        return None
    return float(array.max(axis=1).astype(np.float64).mean())


def maximum_standard_deviation(samples: np.ndarray) -> float | None:
    """Standard deviation of the per-trajectory maxima, with ``ddof=0``.

    Returns ``None`` when the trajectories have no remaining slots.
    """
    array = _as_samples(samples)
    if array.shape[1] == 0:
        return None
    return float(np.std(array.max(axis=1).astype(np.float64), ddof=0))


def forecast_remaining(
    filter: BayesianFilter,
    n_trajectories: int,
    rng: np.random.Generator | int | None = None,
) -> FutureForecast:
    """Sample remaining prices and summarize them."""
    samples = sample_futures(filter, n_trajectories, rng=rng)
    return FutureForecast(
        samples=samples,
        expected_prices=expected_remaining_prices(samples),
        expected_maximum=expected_maximum(samples),
        maximum_std=maximum_standard_deviation(samples),
    )
