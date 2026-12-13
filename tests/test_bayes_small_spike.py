"""Joint likelihood of the small-spike prices that share one peak scale."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.bayes.likelihood import uniform_price_likelihood
from turnip.bayes.small_spike import (
    PEAK_SCALE_HIGH,
    PEAK_SCALE_LOW,
    SmallSpikePeakDistribution,
    small_spike_peak_prior,
)
from turnip.price_generator import intceil


def _first_price(price: int, base: int, low: float, high: float) -> float:
    left, right = low, high
    for _ in range(80):
        mid = (left + right) / 2.0
        if intceil(mid * base) < price:
            left = mid
        else:
            right = mid
    return right


def test_peak_scale_prior_is_uniform_on_the_generator_interval() -> None:
    prior = small_spike_peak_prior()
    assert prior.edges[0] == pytest.approx(PEAK_SCALE_LOW)
    assert prior.edges[-1] == pytest.approx(PEAK_SCALE_HIGH)
    np.testing.assert_allclose(np.diff(prior.edges), prior.spacing, atol=1e-12)
    assert prior.spacing == pytest.approx(0.0005)
    assert np.all(prior.mass >= 0.0)
    assert prior.total_mass() == pytest.approx(1.0)
    assert prior.mean() == pytest.approx(1.7)


def test_center_likelihood_matches_the_uniform_price_primitive() -> None:
    prior = small_spike_peak_prior(spacing=0.01)
    price = intceil(1.7 * 100)
    assert prior.likelihood_peak(price, 100) == pytest.approx(
        uniform_price_likelihood(price, 100, PEAK_SCALE_LOW, PEAK_SCALE_HIGH)
    )
    posterior = prior.condition_peak(price, 100)
    assert np.array_equal(posterior.edges, prior.edges)
    assert posterior.total_mass() == pytest.approx(prior.likelihood_peak(price, 100))
    assert posterior.normalize().total_mass() == pytest.approx(1.0)


def test_shoulder_uses_the_shifted_rounding_convention() -> None:
    base = 100
    scale = 1.8
    raw = intceil(1.6 * base)
    observed = raw - 1
    narrow = SmallSpikePeakDistribution(
        np.array([scale, scale + 1e-6]),
        np.array([1.0]),
        1e-6,
    )
    shifted = uniform_price_likelihood(observed, base, PEAK_SCALE_LOW, scale, shift=-1)
    unshifted_raw = uniform_price_likelihood(raw, base, PEAK_SCALE_LOW, scale, shift=0)
    assert observed != raw
    assert narrow.likelihood_shoulder(observed, base) == pytest.approx(shifted, abs=1e-6)
    assert narrow.likelihood_shoulder(observed, base) == pytest.approx(unshifted_raw, abs=1e-6)


def test_shoulder_average_matches_direct_quadrature() -> None:
    base = 100
    observed = intceil(1.5 * base) - 1
    low, high = 1.7, 1.9
    scales = np.linspace(low, high, 41)
    samples = [
        uniform_price_likelihood(observed, base, PEAK_SCALE_LOW, float(scale), shift=-1)
        for scale in scales
    ]
    quadrature = float(np.trapezoid(samples, scales) / (high - low))
    one_bin = SmallSpikePeakDistribution(np.array([low, high]), np.array([1.0]), high - low)
    assert one_bin.likelihood_shoulder(observed, base) == pytest.approx(quadrature, abs=1e-5)


def test_sequential_observations_stay_coupled_through_the_scale() -> None:
    base = 100
    prior = small_spike_peak_prior(spacing=0.002)
    left = intceil(1.8 * base) - 1
    center = intceil(1.85 * base)
    right = intceil(1.75 * base) - 1
    left_probability = prior.likelihood_shoulder(left, base)
    assert left_probability > 0.0
    # Before either shoulder is seen, the left and right calls are the same law.
    assert prior.likelihood_shoulder(right, base) > 0.0
    after_left = prior.condition_shoulder(left, base)
    assert after_left.total_mass() == pytest.approx(left_probability)
    assert np.all(after_left.mass >= 0.0)
    normalized = after_left.normalize()
    assert normalized.total_mass() == pytest.approx(1.0)
    conditional_center = normalized.likelihood_peak(center, base)
    marginal_center = prior.likelihood_peak(center, base)
    assert conditional_center > marginal_center
    after_center = normalized.condition_peak(center, base).normalize()
    conditional_right = after_center.likelihood_shoulder(right, base)
    marginal_right = prior.likelihood_shoulder(right, base)
    joint = left_probability * conditional_center * conditional_right
    independent = left_probability * marginal_center * marginal_right
    assert joint > independent * 1.5


def test_impossible_peak_and_shoulder_observations_leave_zero_mass() -> None:
    prior = small_spike_peak_prior(spacing=0.01)
    assert prior.likelihood_peak(1, 100) == 0.0
    assert prior.likelihood_shoulder(1, 100) == 0.0
    empty = prior.condition_peak(1, 100)
    assert empty.total_mass() == 0.0
    assert empty.normalize().total_mass() == 0.0
    assert prior.condition_shoulder(10_000, 100).normalize().total_mass() == 0.0
    with pytest.raises(ValueError, match="no probability mass"):
        empty.mean()


def test_finer_scale_bins_improve_the_conditional_shoulder_probability() -> None:
    base = 100
    center = intceil(1.7 * base)
    shoulder = intceil(1.5 * base) - 1
    lower = _first_price(center, base, 1.0, 3.0)
    upper = _first_price(center + 1, base, 1.0, 3.0)
    exact = SmallSpikePeakDistribution(
        np.array([lower, upper]),
        np.array([1.0]),
        upper - lower,
    ).likelihood_shoulder(shoulder, base)
    coarse = small_spike_peak_prior(spacing=0.05)
    fine = small_spike_peak_prior(spacing=0.001)
    coarse_error = abs(
        coarse.condition_peak(center, base).normalize().likelihood_shoulder(shoulder, base) - exact
    )
    fine_error = abs(
        fine.condition_peak(center, base).normalize().likelihood_shoulder(shoulder, base) - exact
    )
    assert coarse_error > 1e-3
    assert fine_error < 1e-6
    assert fine_error < coarse_error
