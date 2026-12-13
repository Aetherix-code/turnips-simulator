"""Decreasing-phase grid: observation, conditioning, and propagation."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.bayes.decreasing import (
    COMMON_DECREMENT,
    DEFAULT_GRID_SPACING,
    FLUCTUATING_DECREMENT,
    DecreasingRateDistribution,
    decreasing_pattern_prior,
    fluctuating_decreasing_prior,
    initial_decreasing_distribution,
    large_spike_decreasing_prior,
    small_spike_decreasing_prior,
)
from turnip.bayes.likelihood import uniform_price_likelihood
from turnip.price_generator import intceil


def test_initialization_is_uniform_and_normalized() -> None:
    distribution = decreasing_pattern_prior()
    assert distribution.spacing == DEFAULT_GRID_SPACING
    assert distribution.edges[0] == pytest.approx(0.85)
    assert distribution.edges[-1] == pytest.approx(0.9)
    np.testing.assert_allclose(np.diff(distribution.edges), DEFAULT_GRID_SPACING, atol=1e-12)
    assert np.all(distribution.mass >= 0.0)
    assert distribution.total_mass() == pytest.approx(1.0)
    assert distribution.mean() == pytest.approx(0.875)
    assert distribution.fixed == COMMON_DECREMENT[0]
    assert distribution.extra == COMMON_DECREMENT[1]


def test_pattern_priors_use_the_generator_intervals() -> None:
    fluctuating = fluctuating_decreasing_prior(spacing=0.01)
    large_spike = large_spike_decreasing_prior(spacing=0.01)
    decreasing = decreasing_pattern_prior(spacing=0.01)
    small_spike = small_spike_decreasing_prior(spacing=0.01)
    assert (fluctuating.edges[0], fluctuating.edges[-1]) == pytest.approx((0.6, 0.8))
    assert (fluctuating.fixed, fluctuating.extra) == FLUCTUATING_DECREMENT
    assert (large_spike.edges[0], large_spike.edges[-1]) == pytest.approx((0.85, 0.9))
    assert (decreasing.edges[0], decreasing.edges[-1]) == pytest.approx((0.85, 0.9))
    assert (large_spike.fixed, large_spike.extra) == COMMON_DECREMENT
    assert (decreasing.fixed, decreasing.extra) == COMMON_DECREMENT
    assert (small_spike.edges[0], small_spike.edges[-1]) == pytest.approx((0.4, 0.9))
    assert (small_spike.fixed, small_spike.extra) == COMMON_DECREMENT


def test_one_price_matches_the_uniform_likelihood_and_then_concentrates() -> None:
    distribution = decreasing_pattern_prior()
    price = intceil(0.875 * 100)
    exact = uniform_price_likelihood(price, 100, 0.85, 0.9)
    assert distribution.likelihood(price, 100) == pytest.approx(exact)
    posterior = distribution.condition(price, 100)
    assert np.array_equal(posterior.edges, distribution.edges)
    assert posterior.total_mass() == pytest.approx(exact)
    assert np.all(posterior.mass >= 0.0)
    normalized = posterior.normalize()
    assert normalized.total_mass() == pytest.approx(1.0)
    assert normalized.likelihood(price, 100) > distribution.likelihood(price, 100)


def test_sequential_observations_remain_dependent_after_propagation() -> None:
    distribution = decreasing_pattern_prior(spacing=0.002)
    base = 100
    high = intceil(0.89 * base)
    low = intceil(0.86 * base)
    assert high != low
    assert distribution.likelihood(high, base) > 0.0
    assert distribution.likelihood(low, base) > 0.0
    after_high = distribution.condition(high, base).normalize().propagate()
    after_low = distribution.condition(low, base).normalize().propagate()
    assert after_high.mean() > after_low.mean()
    later_price = intceil(after_low.mean() * base)
    assert after_low.likelihood(later_price, base) != after_high.likelihood(later_price, base)


def test_propagation_moves_mass_toward_lower_multipliers() -> None:
    distribution = decreasing_pattern_prior()
    moved = distribution.propagate()
    assert moved.edges[0] < distribution.edges[0]
    assert moved.edges[-1] < distribution.edges[-1]
    assert moved.total_mass() == pytest.approx(1.0)
    assert np.all(moved.mass >= 0.0)
    assert moved.mean() == pytest.approx(distribution.mean() - (0.03 + 0.01), abs=1e-6)
    lowered = intceil(0.82 * 100)
    assert distribution.likelihood(lowered, 100) == 0.0
    assert moved.likelihood(lowered, 100) > 0.0


def test_both_decrement_laws_shift_the_mean_by_their_expectation() -> None:
    fluctuating = fluctuating_decreasing_prior(spacing=0.002)
    decreasing = decreasing_pattern_prior(spacing=0.002)
    assert fluctuating.mean() - fluctuating.propagate().mean() == pytest.approx(0.07, abs=1e-6)
    assert decreasing.mean() - decreasing.propagate().mean() == pytest.approx(0.04, abs=1e-6)


def test_impossible_observation_leaves_zero_mass() -> None:
    distribution = decreasing_pattern_prior(spacing=0.002)
    assert distribution.likelihood(1, 100) == 0.0
    impossible = distribution.condition(1, 100)
    assert impossible.total_mass() == 0.0
    assert np.all(impossible.mass == 0.0)
    normalized = impossible.normalize()
    assert normalized.total_mass() == 0.0
    with pytest.raises(ValueError, match="no probability mass"):
        normalized.mean()
    assert normalized.likelihood(intceil(0.87 * 100), 100) == 0.0


def test_mass_below_a_threshold_matches_the_triangular_convolution() -> None:
    """U on [0.5, 0.6] minus V on [0.1, 0.2] is the triangle of height 10 on [0.3, 0.5]."""
    moved = initial_decreasing_distribution(0.5, 0.6, 0.1, 0.1, spacing=0.01).propagate()
    below = float(moved.mass[moved.edges[1:] <= 0.35 + 1e-12].sum())
    assert below == pytest.approx(0.125, abs=1e-12)
    assert moved.mean() == pytest.approx(0.4, abs=1e-12)


def test_finer_bins_improve_the_uniform_within_bin_price_probability() -> None:
    low = (28 - 0.99999) / 80
    high = (28 + 0.00001) / 80
    analytic = 50.0 * ((high - 0.3) ** 2 - (low - 0.3) ** 2)
    coarse = initial_decreasing_distribution(0.5, 0.6, 0.1, 0.1, spacing=0.02).propagate()
    fine = initial_decreasing_distribution(0.5, 0.6, 0.1, 0.1, spacing=0.0005).propagate()
    coarse_error = abs(coarse.likelihood(28, 80) - analytic)
    fine_error = abs(fine.likelihood(28, 80) - analytic)
    assert fine_error < 1e-5
    assert coarse_error > 1e-3
    assert fine_error < coarse_error


def test_propagation_below_zero_keeps_nonnegative_mass() -> None:
    distribution = initial_decreasing_distribution(0.01, 0.02, 0.03, 0.02, spacing=0.001)
    moved = distribution.propagate()
    assert moved.edges[0] < 0.0
    assert moved.total_mass() == pytest.approx(distribution.total_mass())
    assert np.all(moved.mass >= 0.0)
    assert moved.likelihood(100, 100) == 0.0
    assert isinstance(moved, DecreasingRateDistribution)
