"""Conditional samples of unobserved selling prices. No trading decisions."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from turnip.bayes import (
    BayesianFilter,
    configurations,
    decreasing_pattern_prior,
    sample_futures,
)
from turnip.bayes.decreasing import DecreasingRateDistribution
from turnip.bayes.prediction import (
    expected_maximum,
    expected_remaining_prices,
    forecast_remaining,
    maximum_standard_deviation,
)
from turnip.price_generator import (
    N_PATTERNS,
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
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


def test_sample_shapes_match_the_number_of_remaining_slots() -> None:
    spacing = 0.02
    prior = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=spacing)
    full = sample_futures(prior, 8, rng=0)
    assert full.shape == (8, N_SLOTS)
    assert full.dtype == np.int64

    filt = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=spacing)
    dist = decreasing_pattern_prior(spacing=spacing)
    for slot in range(3):
        center = int(dist.mean() * 100)
        price = _likeliest(dist, 100, range(center - 8, center + 9))
        assert filt.observe(slot, price) > 0.0
        dist = dist.condition(price, 100).normalize().propagate()
    partial = sample_futures(filt, 8, rng=0)
    assert partial.shape == (8, N_SLOTS - 3)


def test_identical_seeds_reproduce_the_same_trajectories() -> None:
    def opened() -> BayesianFilter:
        filt = BayesianFilter(100, spacing=0.02)
        filt.observe(0, 100)
        return filt

    first = sample_futures(opened(), 12, rng=11)
    second = sample_futures(opened(), 12, rng=11)
    third = sample_futures(opened(), 12, rng=np.random.default_rng(11))
    other = sample_futures(opened(), 12, rng=12)
    assert np.array_equal(first, second)
    assert np.array_equal(first, third)
    assert not np.array_equal(first, other)


def test_prediction_does_not_mutate_the_filter() -> None:
    filt = BayesianFilter(100, _one_hot(PATTERN_DECREASING))
    filt.observe(0, intceil(0.875 * 100))
    index = _index(PATTERN_DECREASING, ())
    latent = filt._latents[index]
    assert latent is not None and latent.decreasing is not None
    mass = latent.decreasing.mass.copy()
    mass_id = id(latent.decreasing.mass)
    weights = filt.configuration_posterior().copy()
    slot = filt.next_slot
    base = filt.base
    sample_futures(filt, 24, rng=5)
    assert filt.next_slot == slot
    assert filt.base == base
    assert filt.configuration_posterior() == pytest.approx(weights)
    assert id(filt._latents[index].decreasing.mass) == mass_id
    assert np.array_equal(filt._latents[index].decreasing.mass, mass)


def test_configuration_posterior_selects_the_sampled_phase() -> None:
    filt = BayesianFilter(100, np.full(N_PATTERNS, 0.25), spacing=0.01)
    filt.observe(0, 50)
    assert filt.pattern_posterior()[PATTERN_SMALL_SPIKE] == pytest.approx(1.0)
    samples = sample_futures(filt, 512, rng=2)
    # k=1 opens its spike on slot 1. k=2..7 are still decreasing there.
    fraction = float(np.mean(samples[:, 0] >= 90))
    assert 0.08 < fraction < 0.22


def test_decreasing_continuation_uses_the_already_propagated_rate() -> None:
    base = 100
    filt = BayesianFilter(base, _one_hot(PATTERN_DECREASING))
    first = intceil(0.875 * base)
    filt.observe(0, first)
    view = filt.latent_views()[_index(PATTERN_DECREASING, ())]
    assert view is not None and view.decreasing is not None
    assert view.decreasing.mean() == pytest.approx(0.835, abs=1e-3)
    samples = sample_futures(filt, 512, rng=0)
    assert samples.shape == (512, 11)
    opening = samples[:, 0]
    assert float(np.mean(np.isin(opening, [83, 84, 85]))) > 0.98
    assert opening.mean() == pytest.approx(84.0, abs=0.35)
    low = samples[opening == 83, 1]
    high = samples[opening == 85, 1]
    assert low.size > 50 and high.size > 50
    assert high.mean() > low.mean() + 0.5
    assert samples[:, 0].mean() > samples[:, 1].mean()


def test_unconditional_decreasing_week_keeps_one_decreasing_path() -> None:
    filt = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=0.01)
    samples = sample_futures(filt, 128, rng=1)
    assert samples.shape == (128, N_SLOTS)
    assert samples[:, 0].mean() > samples[:, -1].mean() + 25


def test_small_spike_center_and_shoulders_share_one_scale() -> None:
    base = 100
    high = intceil(1.1 * base)
    filt = BayesianFilter(base, _one_hot(PATTERN_SMALL_SPIKE))
    filt.observe(0, high)
    filt.observe(1, high)
    assert filt.configuration_posterior()[_index(PATTERN_SMALL_SPIKE, (0,))] == pytest.approx(1.0)
    samples = sample_futures(filt, 400, rng=3)
    left = samples[:, 0].astype(np.float64)
    center = samples[:, 1].astype(np.float64)
    fresh = samples[:, 3].astype(np.float64)
    assert np.corrcoef(left, center)[0, 1] > 0.3
    assert abs(float(np.corrcoef(center, fresh)[0, 1])) < 0.3
    assert center.mean() > 150
    assert 40 < fresh.mean() < 95


def test_observed_shoulder_raises_the_conditional_center() -> None:
    base = 100
    high = intceil(1.1 * base)
    shoulder = intceil(1.8 * base) - 1

    def after_highs() -> BayesianFilter:
        filt = BayesianFilter(base, _one_hot(PATTERN_SMALL_SPIKE))
        filt.observe(0, high)
        filt.observe(1, high)
        return filt

    unconditional = sample_futures(after_highs(), 400, rng=4)
    conditioned = after_highs()
    conditioned.observe(2, shoulder)
    conditional = sample_futures(conditioned, 400, rng=5)
    assert conditional[:, 0].mean() > unconditional[:, 1].mean() + 8


def test_next_large_spike_band_is_not_a_continued_decreasing_rate() -> None:
    base = 100
    filt = BayesianFilter(base, _one_hot(PATTERN_LARGE_SPIKE))
    filt.observe(0, intceil(0.87 * base))
    filt.observe(1, intceil(1.1 * base))
    assert filt.configuration_posterior()[_index(PATTERN_LARGE_SPIKE, (1,))] == pytest.approx(1.0)
    samples = sample_futures(filt, 64, rng=6)
    # Slot 2 is randfloat(1.4, 2.0), not the decremented rate near 0.83.
    assert samples[:, 0].mean() > 150
    assert samples[:, 0].max() < 220


def test_expected_maximum_averages_trajectory_maxima() -> None:
    samples = np.array([[10, 30], [20, 15]], dtype=np.int64)
    assert expected_remaining_prices(samples) == pytest.approx([15.0, 22.5])
    assert expected_maximum(samples) == pytest.approx(25.0)
    assert maximum_standard_deviation(samples) == pytest.approx(5.0)
    forecast = forecast_remaining(
        BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=0.05),
        16,
        rng=0,
    )
    assert forecast.expected_maximum == pytest.approx(expected_maximum(forecast.samples))
    assert forecast.maximum_std == pytest.approx(maximum_standard_deviation(forecast.samples))


def test_finished_week_has_no_remaining_prices() -> None:
    spacing = 0.05
    filt = BayesianFilter(100, _one_hot(PATTERN_DECREASING), spacing=spacing)
    dist = decreasing_pattern_prior(spacing=spacing)
    for slot in range(N_SLOTS):
        center = int(dist.mean() * 100)
        price = _likeliest(dist, 100, range(center - 8, center + 9))
        filt.observe(slot, price)
        dist = dist.condition(price, 100).normalize()
        if slot < N_SLOTS - 1:
            dist = dist.propagate()
    samples = sample_futures(filt, 4, rng=0)
    assert samples.shape == (4, 0)
    forecast = forecast_remaining(filt, 4, rng=1)
    assert forecast.expected_prices.shape == (0,)
    assert forecast.expected_maximum is None
    assert forecast.maximum_std is None
    assert filt.next_slot == N_SLOTS


def test_zero_posterior_is_not_sampled_as_uniform() -> None:
    filt = BayesianFilter(100, spacing=0.01)
    assert filt.observe(0, 1) == 0.0
    weights = filt.configuration_posterior().copy()
    with pytest.raises(ValueError, match="no probability mass"):
        sample_futures(filt, 8, rng=0)
    assert filt.next_slot == 1
    assert np.array_equal(filt.configuration_posterior(), weights)
    empty = np.zeros((3, 0), dtype=np.int64)
    assert expected_maximum(empty) is None
    assert maximum_standard_deviation(empty) is None


def test_prediction_reads_only_the_filter() -> None:
    assert tuple(inspect.signature(sample_futures).parameters) == (
        "filter",
        "n_trajectories",
        "rng",
    )

    def from_public_price(price: int) -> BayesianFilter:
        filt = BayesianFilter(100, spacing=0.02)
        filt.observe(0, price)
        return filt

    same_a = sample_futures(from_public_price(100), 16, rng=7)
    same_b = sample_futures(from_public_price(100), 16, rng=7)
    different = sample_futures(from_public_price(70), 16, rng=7)
    assert np.array_equal(same_a, same_b)
    assert not np.array_equal(same_a, different)
