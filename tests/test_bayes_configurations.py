"""Priors over the discrete phase configurations, without a posterior update."""

from __future__ import annotations

import numpy as np

from turnip.bayes import (
    conditional_configuration_prior,
    configuration_prior,
    configurations,
    initial_configuration_prior,
    initial_pattern_prior,
    propagate_pattern_prior,
)
from turnip.price_generator import (
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_FLUCTUATING,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
    PATTERN_TRANSITION,
    stationary_distribution,
)


def _by_parameters() -> dict[tuple[int, tuple[int, ...]], object]:
    return {(item.pattern, item.parameters): item for item in configurations()}


def test_there_are_72_configurations_with_the_generator_branch_counts() -> None:
    items = configurations()
    assert len(items) == 72
    counts = {pattern: 0 for pattern in range(4)}
    for item in items:
        counts[item.pattern] += 1
    fluctuating = sum(7 - hi1 for _dec1 in (3, 2) for hi1 in range(7))
    assert fluctuating == 56
    assert counts == {
        PATTERN_FLUCTUATING: fluctuating,
        PATTERN_LARGE_SPIKE: 7,
        PATTERN_DECREASING: 1,
        PATTERN_SMALL_SPIKE: 8,
    }


def test_every_configuration_assigns_a_type_to_twelve_selling_slots() -> None:
    for item in configurations():
        assert sum(phase.length for phase in item.phases) == N_SLOTS
        assert all(phase.length > 0 for phase in item.phases)
        assert len(item.slot_types) == N_SLOTS
        assert item.slot_types == tuple(
            phase.kind for phase in item.phases for _ in range(phase.length)
        )


def _lengths(item) -> list[tuple[str, int]]:
    return [(phase.kind, phase.length) for phase in item.phases]


def test_phase_structures_follow_the_generator_draws() -> None:
    for item in configurations():
        if item.pattern == PATTERN_FLUCTUATING:
            dec1, hi1, hi3 = item.parameters
            hi2 = (7 - hi1) - hi3
            expected = [
                ("high", hi1),
                ("decreasing", dec1),
                ("high", hi2),
                ("decreasing", 5 - dec1),
                ("high", hi3),
            ]
        elif item.pattern == PATTERN_LARGE_SPIKE:
            (k,) = item.parameters
            expected = [("decreasing", k), ("spike", 5), ("low", 7 - k)]
        elif item.pattern == PATTERN_DECREASING:
            assert item.parameters == ()
            expected = [("decreasing", 12)]
        else:
            (k,) = item.parameters
            expected = [("decreasing", k), ("spike", 5), ("decreasing", 7 - k)]
        assert _lengths(item) == [part for part in expected if part[1] > 0]


def test_conditional_priors_follow_the_nested_draws_and_sum_to_one() -> None:
    found = _by_parameters()
    wide = found[(PATTERN_FLUCTUATING, (2, 0, 0))]
    narrow = found[(PATTERN_FLUCTUATING, (3, 6, 0))]
    np.testing.assert_allclose(wide.conditional_prior, 0.5 / 7 / 7)
    np.testing.assert_allclose(narrow.conditional_prior, 0.5 / 7)
    assert narrow.conditional_prior > wide.conditional_prior

    for pattern, expected in (
        (PATTERN_FLUCTUATING, None),
        (PATTERN_LARGE_SPIKE, 1.0 / 7.0),
        (PATTERN_DECREASING, 1.0),
        (PATTERN_SMALL_SPIKE, 1.0 / 8.0),
    ):
        prior = conditional_configuration_prior(pattern)
        assert np.all(prior >= 0)
        np.testing.assert_allclose(prior.sum(), 1.0)
        if expected is not None:
            np.testing.assert_allclose(prior, expected)


def test_initial_configuration_prior_uses_the_stationary_pattern_prior() -> None:
    pattern_prior = initial_pattern_prior()
    np.testing.assert_allclose(pattern_prior, stationary_distribution())
    np.testing.assert_allclose(pattern_prior.sum(), 1.0)
    combined = initial_configuration_prior()
    assert combined.shape == (72,)
    assert np.all(combined >= 0)
    np.testing.assert_allclose(combined.sum(), 1.0)
    np.testing.assert_allclose(combined, configuration_prior(pattern_prior))
    decreasing = next(item for item in configurations() if item.pattern == PATTERN_DECREASING)
    index = configurations().index(decreasing)
    np.testing.assert_allclose(combined[index], pattern_prior[PATTERN_DECREASING])


def test_propagate_pattern_prior_multiplies_by_the_transition_matrix() -> None:
    for pattern in range(4):
        previous = np.zeros(4)
        previous[pattern] = 1.0
        np.testing.assert_allclose(propagate_pattern_prior(previous), PATTERN_TRANSITION[pattern])
    previous = np.array([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(propagate_pattern_prior(previous), previous @ PATTERN_TRANSITION)
    stationary = initial_pattern_prior()
    np.testing.assert_allclose(propagate_pattern_prior(stationary), stationary)
