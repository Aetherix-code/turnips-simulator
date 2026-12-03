"""Simulator acceptance tests (spec section 2.5) and generator unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.price_generator import (
    N_PATTERNS,
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_LARGE_SPIKE,
    PATTERN_TRANSITION,
    PriceGenerator,
    Week,
    gen_week,
    generate_weeks,
    stationary_distribution,
    weeks_to_arrays,
)


def test_week_has_twelve_positive_integer_prices() -> None:
    gen = PriceGenerator(seed=1)
    for week in gen.weeks(500):
        assert len(week.prices) == N_SLOTS
        assert week.prices.dtype == np.int64
        assert (week.prices > 0).all()
        assert 90 <= week.base <= 110
        assert 0 <= week.pattern < N_PATTERNS


@pytest.mark.slow
def test_price_ceiling(sample_200k) -> None:
    """Theoretical maximum is 6.0 x 110 = 660."""
    assert sample_200k["prices"].max() <= 660


@pytest.mark.slow
def test_decreasing_pattern_never_increases(sample_200k) -> None:
    decreasing = sample_200k["prices"][sample_200k["patterns"] == PATTERN_DECREASING]
    assert len(decreasing) > 1_000
    assert (np.diff(decreasing, axis=1) <= 0).all()


@pytest.mark.slow
def test_large_spike_reaches_twice_the_base(sample_200k) -> None:
    mask = sample_200k["patterns"] == PATTERN_LARGE_SPIKE
    maxima = sample_200k["prices"][mask].max(axis=1)
    bases = sample_200k["bases"][mask]
    assert (maxima >= 2 * bases).all()


def test_transition_matrix_rows_sum_to_one() -> None:
    assert PATTERN_TRANSITION.shape == (N_PATTERNS, N_PATTERNS)
    assert np.all(PATTERN_TRANSITION >= 0)
    np.testing.assert_allclose(PATTERN_TRANSITION.sum(axis=1), 1.0)


def test_stationary_distribution_matches_reference() -> None:
    expected = np.array([0.3463, 0.2474, 0.1476, 0.2588])
    np.testing.assert_allclose(stationary_distribution(), expected, atol=1e-3)


@pytest.mark.slow
def test_stationary_frequencies(sample_200k) -> None:
    """Pattern shares over 200k weeks, within +-0.6 percentage points."""
    counts = np.bincount(sample_200k["patterns"], minlength=N_PATTERNS)
    share = counts / counts.sum()
    expected = np.array([0.3463, 0.2474, 0.1476, 0.2588])
    assert np.max(np.abs(share - expected)) < 0.006


@pytest.mark.slow
def test_per_slot_mean_ratios(sample_200k) -> None:
    ratios = sample_200k["prices"] / sample_200k["bases"][:, None]
    expected = np.array(
        [0.911, 0.889, 0.915, 1.044, 1.093, 1.092, 1.078, 1.085, 1.046, 0.965, 0.795, 0.745]
    )
    np.testing.assert_allclose(ratios.mean(axis=0), expected, atol=0.02)


def test_same_seed_same_series() -> None:
    first = [w.prices.tolist() for w in PriceGenerator(seed=42).weeks(50)]
    second = [w.prices.tolist() for w in PriceGenerator(seed=42).weeks(50)]
    assert first == second


def test_different_seed_different_series() -> None:
    first = [w.prices.tolist() for w in PriceGenerator(seed=42).weeks(50)]
    second = [w.prices.tolist() for w in PriceGenerator(seed=43).weeks(50)]
    assert first != second


def test_generator_chain_tracks_previous_pattern() -> None:
    gen = PriceGenerator(seed=7, prev_pattern=2)
    first = gen.next_week()
    assert gen.prev_pattern == first.pattern
    second = gen.next_week()
    assert gen.prev_pattern == second.pattern
    assert gen.n_generated == 2


def test_gen_week_rejects_invalid_previous_pattern() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        gen_week(rng, 4)
    with pytest.raises(ValueError):
        gen_week(rng, -1)


def test_generate_weeks_chain_is_consistent() -> None:
    rng = np.random.default_rng(3)
    weeks = generate_weeks(rng, 20)
    arrays = weeks_to_arrays(weeks)
    assert arrays["prices"].shape == (20, N_SLOTS)
    assert arrays["patterns"].shape == (20,)


def test_week_helpers() -> None:
    week = Week(
        pattern=1, base=100, prices=np.array([50, 60, 70, 80, 90, 100, 110, 300, 120, 60, 55, 50])
    )
    assert week.pattern_name == "large_spike"
    assert week.max_price == 300
    assert week.best_slot == 7
    assert len(week) == N_SLOTS
    np.testing.assert_allclose(week.ratios[0], 0.5)
    assert week.to_dict()["base"] == 100


def test_week_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        Week(pattern=0, base=100, prices=np.arange(11))
