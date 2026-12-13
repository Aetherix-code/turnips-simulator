"""Posterior updates over the 72 configurations. No future prices and no trades."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.bayes import (
    DEFAULT_GRID_SPACING,
    BayesianFilter,
    configuration_prior,
    configurations,
    decreasing_pattern_prior,
    fluctuating_decreasing_prior,
    initial_configuration_prior,
    initial_pattern_prior,
    large_spike_decreasing_prior,
    propagate_pattern_prior,
    small_spike_decreasing_prior,
    small_spike_peak_prior,
    uniform_price_likelihood,
)
from turnip.bayes.decreasing import DecreasingRateDistribution
from turnip.price_generator import (
    N_PATTERNS,
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_FLUCTUATING,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
    PATTERN_TRANSITION,
    gen_week,
    intceil,
)


def _one_hot(pattern: int) -> np.ndarray:
    prior = np.zeros(N_PATTERNS, dtype=np.float64)
    prior[pattern] = 1.0
    return prior


def _index(pattern: int, parameters: tuple[int, ...]) -> int:
    for index, config in enumerate(configurations()):
        if config.pattern == pattern and config.parameters == parameters:
            return index
    raise AssertionError((pattern, parameters))


def _likeliest(dist: DecreasingRateDistribution, base: int, prices: range) -> int:
    best_price = 0
    best = -1.0
    for price in prices:
        likelihood = dist.likelihood(price, base)
        if likelihood > best:
            best = likelihood
            best_price = price
    assert best > 0.0
    return best_price


def test_initialization_matches_the_pattern_and_configuration_priors() -> None:
    filt = BayesianFilter(100)
    assert filt.base == 100
    assert filt.next_slot == 0
    assert filt.spacing == DEFAULT_GRID_SPACING
    assert not filt.impossible
    assert filt.pattern_posterior() == pytest.approx(initial_pattern_prior())
    assert filt.configuration_posterior() == pytest.approx(initial_configuration_prior())
    assert filt.configuration_posterior().sum() == pytest.approx(1.0)

    custom = np.array([0.1, 0.2, 0.3, 0.4])
    custom_filter = BayesianFilter(110, custom, spacing=0.01)
    assert custom_filter.base == 110
    assert custom_filter.pattern_posterior() == pytest.approx(custom)
    assert custom_filter.configuration_posterior() == pytest.approx(configuration_prior(custom))
    with pytest.raises(ValueError):
        BayesianFilter(0)


def test_valid_observations_stay_normalized() -> None:
    spacing = 0.01
    filt = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=spacing)
    dist = decreasing_pattern_prior(spacing=spacing)
    for slot in range(4):
        price = _likeliest(dist, 100, range(70, 100))
        marginal = filt.observe(slot, price)
        assert marginal > 0.0
        assert filt.configuration_posterior().sum() == pytest.approx(1.0)
        assert filt.pattern_posterior().sum() == pytest.approx(1.0)
        assert np.min(filt.configuration_posterior()) >= 0.0
        grouped = np.zeros(N_PATTERNS)
        for weight, config in zip(filt.configuration_posterior(), configurations(), strict=True):
            grouped[config.pattern] += weight
        assert grouped == pytest.approx(filt.pattern_posterior())
        dist = dist.condition(price, 100).normalize().propagate()


def test_incompatible_configurations_are_eliminated() -> None:
    """Price 50 is inside only the small-spike opening rate (0.4, 0.9]."""
    filt = BayesianFilter(100, np.full(N_PATTERNS, 0.25), spacing=0.01)
    assert filt.observe(0, 50) > 0.0
    posterior = filt.configuration_posterior()
    survivors = []
    for index, config in enumerate(configurations()):
        if config.pattern == PATTERN_SMALL_SPIKE and config.parameters[0] >= 1:
            survivors.append(index)
            assert posterior[index] == pytest.approx(1.0 / 7.0)
        else:
            assert posterior[index] == pytest.approx(0.0)
    assert len(survivors) == 7
    assert filt.pattern_posterior() == pytest.approx([0.0, 0.0, 0.0, 1.0])


def test_manual_bayes_calculation_for_one_selling_price() -> None:
    spacing = 0.01
    base = 100
    price = 50
    prior = np.full(N_PATTERNS, 0.25)
    likelihood = small_spike_decreasing_prior(spacing=spacing).likelihood(price, base)
    assert likelihood > 0.0
    # Seven of the eight small-spike configurations can open on this price,
    # and they share one likelihood. Every other configuration is impossible.
    marginal = 0.25 * (7.0 / 8.0) * likelihood
    filt = BayesianFilter(base, prior, spacing=spacing)
    assert filt.observe(0, price) == pytest.approx(marginal)
    assert filt.pattern_posterior() == pytest.approx([0.0, 0.0, 0.0, 1.0])
    survivor = _index(PATTERN_SMALL_SPIKE, (3,))
    assert filt.configuration_posterior()[survivor] == pytest.approx(1.0 / 7.0)


def test_decreasing_phase_observations_stay_dependent() -> None:
    spacing = DEFAULT_GRID_SPACING
    base = 100
    dist = decreasing_pattern_prior(spacing=spacing)
    filt = BayesianFilter(base, _one_hot(PATTERN_DECREASING), spacing=spacing)
    first = intceil(0.875 * base)
    assert filt.observe(0, first) == pytest.approx(dist.likelihood(first, base))
    dist = dist.condition(first, base).normalize().propagate()
    # 84 is in the decremented rate and outside the original (0.85, 0.9] interval.
    second = _likeliest(dist, base, range(80, 90))
    fresh = decreasing_pattern_prior(spacing=spacing).likelihood(second, base)
    chained = dist.likelihood(second, base)
    assert chained > 0.2
    assert fresh < 1e-6
    assert filt.observe(1, second) == pytest.approx(chained)
    dist = dist.condition(second, base).normalize().propagate()
    third = _likeliest(dist, base, range(int(dist.mean() * base) - 6, int(dist.mean() * base) + 7))
    assert filt.observe(2, third) == pytest.approx(dist.likelihood(third, base))
    assert filt.pattern_posterior() == pytest.approx(_one_hot(PATTERN_DECREASING))


def test_decreasing_week_uses_twelve_selling_prices_and_keeps_sunday_as_base() -> None:
    spacing = 0.02
    base = 100
    dist = decreasing_pattern_prior(spacing=spacing)
    filt = BayesianFilter(base, _one_hot(PATTERN_DECREASING), spacing=spacing)
    last = 0
    for slot in range(N_SLOTS):
        center = int(dist.mean() * base)
        price = _likeliest(dist, base, range(center - 8, center + 9))
        assert filt.observe(slot, price) == pytest.approx(dist.likelihood(price, base))
        assert filt.configuration_posterior().sum() == pytest.approx(1.0)
        dist = dist.condition(price, base).normalize()
        if slot < N_SLOTS - 1:
            dist = dist.propagate()
        last = price
    assert filt.next_slot == N_SLOTS
    assert filt.base == base
    with pytest.raises(ValueError, match="0..11"):
        filt.observe(N_SLOTS, last)
    with pytest.raises(ValueError, match="already observed"):
        filt.observe(N_SLOTS - 1, last)


def test_fluctuating_weeks_reset_each_decreasing_phase() -> None:
    spacing = 0.01
    base = 100
    index = _index(PATTERN_FLUCTUATING, (2, 0, 0))
    config = configurations()[index]
    assert config.slot_types == (
        "decreasing",
        "decreasing",
        *("high",) * 7,
        *("decreasing",) * 3,
    )
    opening = fluctuating_decreasing_prior(spacing=spacing)
    first = _likeliest(opening, base, range(60, 85))
    assert uniform_price_likelihood(first, base, 0.9, 1.4) == 0.0
    carried = opening.condition(first, base).normalize().propagate()
    second = _likeliest(carried, base, range(40, 90))
    assert uniform_price_likelihood(second, base, 0.9, 1.4) == 0.0
    carried = carried.condition(second, base).normalize()

    filt = BayesianFilter(base, _one_hot(PATTERN_FLUCTUATING), spacing=spacing)
    assert filt.observe(0, first) > 0.0
    for config_index, item in enumerate(configurations()):
        weight = filt.configuration_posterior()[config_index]
        alive = item.pattern == PATTERN_FLUCTUATING and item.parameters[1] == 0
        assert weight == pytest.approx(0.0) or alive
        if alive:
            assert weight > 0.0
    assert filt.observe(1, second) > 0.0
    high = intceil(1.1 * base)
    assert uniform_price_likelihood(high, base, 0.9, 1.4) > 0.0
    for slot in range(2, 9):
        assert filt.observe(slot, high) > 0.0
    assert filt.configuration_posterior()[index] == pytest.approx(1.0)

    fresh = fluctuating_decreasing_prior(spacing=spacing)
    restart = 0
    gap = -1.0
    for price in range(50, 100):
        difference = fresh.likelihood(price, base) - carried.likelihood(price, base)
        if difference > gap:
            gap = difference
            restart = price
    assert gap > 0.01
    assert filt.observe(9, restart) == pytest.approx(fresh.likelihood(restart, base))


def test_large_spike_slots_follow_the_generator_bands() -> None:
    spacing = DEFAULT_GRID_SPACING
    base = 100
    filt = BayesianFilter(base, _one_hot(PATTERN_LARGE_SPIKE), spacing=spacing)
    opening = large_spike_decreasing_prior(spacing=spacing)
    first = intceil(0.87 * base)
    assert opening.likelihood(first, base) > 0.0
    assert filt.observe(0, first) == pytest.approx(opening.likelihood(first, base))

    bands = ((0.9, 1.4), (1.4, 2.0), (2.0, 6.0), (1.4, 2.0), (0.9, 1.4))
    multipliers = (1.1, 1.6, 3.0, 1.5, 1.05)
    prices = [intceil(multiplier * base) for multiplier in multipliers]
    first_band = uniform_price_likelihood(prices[0], base, *bands[0])
    assert first_band > 0.0
    assert filt.observe(1, prices[0]) == pytest.approx(first_band / 7.0)
    assert filt.configuration_posterior()[_index(PATTERN_LARGE_SPIKE, (1,))] == pytest.approx(1.0)
    for slot, (price, band) in enumerate(zip(prices[1:], bands[1:], strict=True), start=2):
        expected = uniform_price_likelihood(price, base, *band)
        assert expected > 0.0
        assert filt.observe(slot, price) == pytest.approx(expected)

    low = intceil(0.6 * base)
    low_likelihood = uniform_price_likelihood(low, base, 0.4, 0.9)
    assert filt.observe(6, low) == pytest.approx(low_likelihood)
    assert filt.observe(7, low) == pytest.approx(low_likelihood)
    assert filt.pattern_posterior() == pytest.approx(_one_hot(PATTERN_LARGE_SPIKE))


def test_small_spike_peak_observations_stay_dependent() -> None:
    spacing = DEFAULT_GRID_SPACING
    base = 100
    filt = BayesianFilter(base, _one_hot(PATTERN_SMALL_SPIKE), spacing=spacing)
    k0 = _index(PATTERN_SMALL_SPIKE, (0,))
    high = intceil(1.1 * base)
    high_likelihood = uniform_price_likelihood(high, base, 0.9, 1.4)
    assert high_likelihood > 0.0
    assert filt.observe(0, high) == pytest.approx(high_likelihood / 8.0)
    assert filt.configuration_posterior()[k0] == pytest.approx(1.0)
    assert filt.observe(1, high) == pytest.approx(high_likelihood)

    left = intceil(1.8 * base) - 1
    center = intceil(1.85 * base)
    right = intceil(1.75 * base) - 1
    peak = small_spike_peak_prior(spacing=spacing)
    marginal_center = peak.likelihood_peak(center, base)
    assert peak.likelihood_shoulder(left, base) > 0.0
    assert filt.observe(2, left) == pytest.approx(peak.likelihood_shoulder(left, base))
    peak = peak.condition_shoulder(left, base).normalize()
    conditional_center = peak.likelihood_peak(center, base)
    assert conditional_center > marginal_center
    assert filt.observe(3, center) == pytest.approx(conditional_center)
    peak = peak.condition_peak(center, base).normalize()
    assert peak.likelihood_shoulder(right, base) > 0.0
    assert filt.observe(4, right) == pytest.approx(peak.likelihood_shoulder(right, base))

    # The decreasing run after the spike is a new draw, not a function of the peak scale.
    fresh = small_spike_decreasing_prior(spacing=spacing)
    later = intceil(0.7 * base)
    assert fresh.likelihood(later, base) > 0.0
    assert filt.observe(5, later) == pytest.approx(fresh.likelihood(later, base))
    assert filt.pattern_posterior() == pytest.approx(_one_hot(PATTERN_SMALL_SPIKE))


def test_reset_starts_an_independent_episode() -> None:
    spacing = 0.01
    filt = BayesianFilter(100, spacing=spacing)
    filt.observe(0, 50)
    assert filt.pattern_posterior()[PATTERN_SMALL_SPIKE] == pytest.approx(1.0)
    filt.reset(91)
    assert filt.base == 91
    assert filt.next_slot == 0
    assert not filt.impossible
    assert filt.pattern_posterior() == pytest.approx(initial_pattern_prior())
    assert filt.configuration_posterior() == pytest.approx(initial_configuration_prior())

    focused = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=spacing)
    dist = decreasing_pattern_prior(spacing=spacing)
    conditioned = intceil(0.86 * 100)
    assert dist.likelihood(conditioned, 100) > 0.0
    focused.observe(0, conditioned)
    continued = dist.condition(conditioned, 100).normalize().propagate()
    focused.reset(100, _one_hot(PATTERN_DECREASING))
    fresh = decreasing_pattern_prior(spacing=spacing)
    reopened = intceil(0.89 * 100)
    assert fresh.likelihood(reopened, 100) > continued.likelihood(reopened, 100) + 0.01
    assert focused.observe(0, reopened) == pytest.approx(fresh.likelihood(reopened, 100))


def test_duplicate_slot_is_rejected_but_a_repeated_price_is_kept() -> None:
    filt = BayesianFilter(100, spacing=0.01)
    price = 100
    assert filt.observe(0, price) > 0.0
    with pytest.raises(ValueError, match="already observed"):
        filt.observe(0, price + 1)
    repeated = filt.observe(1, price)
    assert repeated > 0.0
    assert filt.next_slot == 2
    with pytest.raises(ValueError, match="already observed"):
        filt.observe(1, price)
    with pytest.raises(ValueError, match="expected slot"):
        filt.observe(3, price)


def test_impossible_observation_is_not_replaced_by_a_uniform_posterior() -> None:
    filt = BayesianFilter(100, spacing=0.01)
    assert filt.observe(0, 1) == 0.0
    assert filt.impossible
    assert filt.pattern_posterior() == pytest.approx(np.zeros(N_PATTERNS))
    assert filt.configuration_posterior() == pytest.approx(np.zeros(len(configurations())))
    assert filt.observe(1, 100) == 0.0
    assert filt.pattern_posterior().sum() == 0.0
    with pytest.raises(ValueError, match="no probability mass"):
        filt.propagated_pattern_prior()
    with pytest.raises(ValueError, match="no probability mass"):
        filt.advance_week(100)
    with pytest.raises(ValueError, match="already observed"):
        filt.observe(1, 90)
    filt.reset(100)
    assert not filt.impossible
    assert filt.pattern_posterior().sum() == pytest.approx(1.0)

    huge = BayesianFilter(100, spacing=0.01)
    assert huge.observe(0, 10_000) == 0.0
    assert huge.pattern_posterior().sum() == 0.0


def test_pattern_prior_propagates_to_the_next_week() -> None:
    spacing = 0.01
    filt = BayesianFilter(100, np.full(N_PATTERNS, 0.25), spacing=spacing)
    filt.observe(0, 50)
    assert filt.pattern_posterior() == pytest.approx(_one_hot(PATTERN_SMALL_SPIKE))
    expected = PATTERN_TRANSITION[PATTERN_SMALL_SPIKE]
    assert filt.propagated_pattern_prior() == pytest.approx(expected)
    assert filt.propagated_pattern_prior() == pytest.approx(
        propagate_pattern_prior(filt.pattern_posterior())
    )
    other = BayesianFilter(104, filt.propagated_pattern_prior(), spacing=spacing)
    filt.advance_week(104)
    assert filt.base == 104
    assert filt.next_slot == 0
    assert not filt.impossible
    assert filt.pattern_posterior() == pytest.approx(expected)
    assert filt.configuration_posterior() == pytest.approx(configuration_prior(expected))
    assert other.pattern_posterior() == pytest.approx(filt.pattern_posterior())
    assert other.configuration_posterior() == pytest.approx(filt.configuration_posterior())


def test_fixed_seed_weeks_leave_the_true_pattern_possible() -> None:
    """Public prices only. The hidden pattern is an external check, not an input.

    A compatible pattern may keep positive probability beside the true one.
    """
    rng = np.random.default_rng(0)
    found = {}
    previous = 0
    for _ in range(200):
        week = gen_week(rng, previous)
        found.setdefault(int(week.pattern), week)
        previous = int(week.pattern)
        if len(found) == N_PATTERNS:
            break
    assert set(found) == set(range(N_PATTERNS))

    for pattern, week in found.items():
        filt = BayesianFilter(int(week.base), spacing=0.005)
        for slot, price in enumerate(week.prices):
            marginal = filt.observe(slot, price)
            assert marginal > 0.0
            assert not filt.impossible
            assert filt.configuration_posterior().sum() == pytest.approx(1.0)
            assert filt.pattern_posterior().sum() == pytest.approx(1.0)
            assert np.min(filt.configuration_posterior()) >= 0.0
        assert filt.pattern_posterior()[pattern] > 0.0
