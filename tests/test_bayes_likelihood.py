"""Uniform multiplier likelihoods, including the float32 boundary."""

from __future__ import annotations

import numpy as np

from turnip.bayes.likelihood import spec_multiplier_interval, uniform_price_likelihood
from turnip.price_generator import intceil


def _spec_likelihood(price: int, base: int, low: float, high: float, shift: int = 0) -> float:
    interval_low, interval_high = spec_multiplier_interval(price, base, shift=shift)
    start, end = (low, high) if low <= high else (high, low)
    overlap = min(interval_high, end) - max(interval_low, start)
    if overlap <= 0.0:
        return 0.0
    return overlap / (end - start)


def test_prices_outside_the_support_have_likelihood_zero() -> None:
    assert uniform_price_likelihood(50, 100, 0.9, 1.4) == 0.0
    assert uniform_price_likelihood(200, 100, 0.9, 1.4) == 0.0
    assert uniform_price_likelihood(50, 100, 1.4, 0.9) == 0.0


def test_a_window_inside_one_price_bin_has_likelihood_one() -> None:
    base = 100
    multiplier = 1.103
    price = intceil(multiplier * base)
    low, high = multiplier - 1e-6, multiplier + 1e-6
    assert intceil(low * base) == price == intceil(high * base)
    np.testing.assert_allclose(uniform_price_likelihood(price, base, low, high), 1.0)
    assert uniform_price_likelihood(price - 1, base, low, high) == 0.0
    assert uniform_price_likelihood(price + 1, base, low, high) == 0.0


def test_a_boundary_window_splits_probability_between_two_prices() -> None:
    base = 100
    low = 1.0
    price = intceil(low * base)
    high = low
    while intceil(high * base) == price:
        high += 1e-4
    low = high - 2e-4
    before = intceil(low * base)
    after = intceil(high * base)
    assert before < after
    probabilities = [
        uniform_price_likelihood(candidate, base, low, high) for candidate in range(before, after + 1)
    ]
    assert sum(value > 0.0 for value in probabilities) >= 2
    assert all(0.0 < value < 1.0 for value in probabilities if value > 0.0)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)


def test_shifted_shoulder_price_uses_the_unshifted_intceil_bin() -> None:
    base = 100
    multiplier = 1.503
    raw = intceil(multiplier * base)
    low, high = multiplier - 1e-6, multiplier + 1e-6
    np.testing.assert_allclose(
        uniform_price_likelihood(raw - 1, base, low, high, shift=-1), 1.0
    )
    assert uniform_price_likelihood(raw, base, low, high, shift=-1) == 0.0
    np.testing.assert_allclose(uniform_price_likelihood(raw, base, low, high, shift=0), 1.0)
    shifted_low, shifted_high = spec_multiplier_interval(raw - 1, base, shift=-1)
    raw_low, raw_high = spec_multiplier_interval(raw, base, shift=0)
    assert shifted_low == raw_low
    assert shifted_high == raw_high


def test_float32_rounding_moves_an_integer_product_into_the_next_price() -> None:
    base = 100
    multiplier = 3.2
    assert intceil(multiplier * base) == 321
    spec_low, spec_high = spec_multiplier_interval(320, base)
    assert spec_low <= multiplier < spec_high
    next_low, next_high = spec_multiplier_interval(321, base)
    assert not (next_low <= multiplier < next_high)
    low, high = multiplier - 1e-9, multiplier + 1e-9
    assert intceil(low * base) == intceil(high * base) == 321
    np.testing.assert_allclose(uniform_price_likelihood(321, base, low, high), 1.0)
    assert uniform_price_likelihood(320, base, low, high) == 0.0


def test_generator_and_spec_likelihoods_agree_away_from_rounding_slivers() -> None:
    base = 100
    low, high = 0.9, 1.4
    total = 0.0
    for price in range(0, 250):
        exact = uniform_price_likelihood(price, base, low, high)
        approximate = _spec_likelihood(price, base, low, high)
        assert abs(exact - approximate) < 1e-6
        total += exact
    np.testing.assert_allclose(total, 1.0, atol=1e-9)
