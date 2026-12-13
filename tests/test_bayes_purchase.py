"""Sunday purchase sizing for the one-week B1 objective."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from turnip.bayes import BayesianFilter, BayesianPolicy
from turnip.bayes.configurations import initial_pattern_prior, propagate_pattern_prior
from turnip.bayes.prediction import FutureForecast
from turnip.bayes.purchase import evaluate_sunday_purchases, purchase_quantity
from turnip.env import TurnipEnv
from turnip.eval_sets import build_eval_set
from turnip.price_generator import N_SLOTS, Week, gen_week

SPACING = 0.05
BASE = 100


def _forecast(expected_maximum: float, calls: list | None = None):
    def forecast(filt, n_trajectories, rng=None):
        del rng
        if calls is not None:
            calls.append((filt.next_slot, int(n_trajectories)))
        return FutureForecast(
            samples=np.zeros((n_trajectories, 1), dtype=np.int64),
            expected_prices=np.full(1, expected_maximum, dtype=np.float64),
            expected_maximum=float(expected_maximum),
            maximum_std=0.0,
        )

    return forecast


def _paths(*rows: list[int]) -> np.ndarray:
    return np.array(rows, dtype=np.int64)


def _flat(price: int, n_paths: int = 2) -> np.ndarray:
    return np.full((n_paths, N_SLOTS), price, dtype=np.int64)


def _info(
    *,
    n_weeks: int,
    bells: int = 100_000,
    base: int = BASE,
    phase: int = 0,
    price: int = BASE,
    held: int = 0,
    privileged_pattern: int = -1,
    privileged_prices: np.ndarray | None = None,
) -> dict:
    hidden = np.zeros(12, dtype=np.int64) if privileged_prices is None else privileged_prices
    return {
        "state": {
            "phase": phase,
            "slot": None if phase == 0 else phase - 1,
            "week_index": 0,
            "n_weeks": n_weeks,
            "base": base,
            "price": price,
            "price_ratio": price / base,
            "held": held,
            "bells": bells,
            "week_start_bells": bells,
            "history_ratios": np.zeros(12),
            "history_mask": np.zeros(12),
            "prev_week_ratios": np.zeros(12),
        },
        "privileged": {"week_pattern": privileged_pattern, "week_prices": hidden},
        "finished_week": {"pattern": privileged_pattern, "prices": hidden},
    }


def test_all_five_actions_use_the_environment_quantity_and_the_shared_sale() -> None:
    bells = 1_000
    paths = _paths(
        [120, *([90] * 11)],
        [110, *([90] * 11)],
    )
    calls: list = []
    decision = evaluate_sunday_purchases(
        BayesianFilter(BASE, spacing=SPACING),
        bells,
        kappa=0.9,
        n_outer=2,
        n_inner=7,
        rng=0,
        forecast=_forecast(0.0, calls),
        trajectories=paths,
    )
    mean_gap = ((120 - BASE) + (110 - BASE)) / 2
    assert [item.action for item in decision.evaluations] == [0, 1, 2, 3, 4]
    assert decision.horizon == "one_week"
    assert decision.objective == "expected_trading_profit"
    for item in decision.evaluations:
        quantity = (bells * item.action) // (4 * BASE)
        assert item.quantity == quantity
        assert item.spent == quantity * BASE
        assert item.expected_profit == pytest.approx(quantity * mean_gap)
    assert decision.action == 4
    assert len(calls) == 2
    assert calls == [(1, 7), (1, 7)]


def test_quantities_match_an_environment_step() -> None:
    week = build_eval_set(n_episodes=1, n_weeks=1, seed=12, name="purchase_qty").episode(0)
    env = TurnipEnv(level="L1", obs_mode="min", B0=1_000)
    for action in range(5):
        _obs, info = env.reset(options={"weeks": week})
        bells = int(info["state"]["bells"])
        base = int(info["state"]["base"])
        _obs, _reward, _terminated, _truncated, info = env.step(action)
        assert int(info["state"]["held"]) == purchase_quantity(bells, base, action)


def test_no_purchase_when_the_simulated_sale_loses_money() -> None:
    decision = evaluate_sunday_purchases(
        BayesianFilter(BASE, spacing=SPACING),
        100_000,
        kappa=0.9,
        n_outer=2,
        n_inner=1,
        rng=0,
        forecast=_forecast(1_000_000.0),
        trajectories=_flat(40),
    )
    assert decision.action == 0
    assert decision.evaluations[0].expected_profit == 0.0
    assert decision.evaluations[4].expected_profit < 0.0


def test_zero_and_insufficient_cash_buy_nothing_without_sampling() -> None:
    calls: list = []
    filt = BayesianFilter(BASE, spacing=SPACING)
    for bells in (0, 50):
        decision = evaluate_sunday_purchases(
            filt,
            bells,
            kappa=0.9,
            n_outer=4,
            n_inner=4,
            rng=0,
            forecast=_forecast(0.0, calls),
        )
        assert decision.action == 0
        assert [item.quantity for item in decision.evaluations] == [0, 0, 0, 0, 0]
    assert calls == []


def test_simulated_sales_do_not_read_later_prices_or_a_zero_posterior_forecast() -> None:
    calls: list = []

    def forecast(filt, n_trajectories, rng=None):
        del n_trajectories, rng
        calls.append(filt.next_slot)
        maximum = 0.0 if filt.next_slot >= 3 else 1_000_000.0
        return FutureForecast(
            samples=np.zeros((1, 1), dtype=np.int64),
            expected_prices=np.zeros(1),
            expected_maximum=maximum,
            maximum_std=0.0,
        )

    early = np.array([100, 100, 80, 999, 999, 999, 999, 999, 999, 999, 999, 999], dtype=np.int64)
    late = early.copy()
    late[3:] = 1
    decision = evaluate_sunday_purchases(
        BayesianFilter(BASE, spacing=SPACING),
        100_000,
        kappa=0.9,
        n_outer=2,
        n_inner=1,
        rng=0,
        forecast=forecast,
        trajectories=np.vstack([early, late]),
    )
    assert calls == [1, 2, 3, 1, 2, 3]
    assert decision.evaluations[4].expected_profit == pytest.approx(1000 * (80 - BASE))

    impossible = np.array([1, 50, 100, *([100] * 9)], dtype=np.int64)
    calls.clear()
    fallback = evaluate_sunday_purchases(
        BayesianFilter(BASE, spacing=SPACING),
        100_000,
        kappa=0.9,
        n_outer=1,
        n_inner=1,
        rng=0,
        forecast=forecast,
        trajectories=impossible.reshape(1, N_SLOTS),
    )
    assert calls == []
    assert fallback.evaluations[4].expected_profit == pytest.approx(1000 * (100 - BASE))


def test_purchase_sizing_does_not_mutate_the_filter_and_repeats_for_a_seed() -> None:
    filt = BayesianFilter(BASE, spacing=SPACING)
    weights = filt.configuration_posterior().copy()
    first = evaluate_sunday_purchases(
        filt,
        100_000,
        kappa=0.9,
        n_outer=3,
        n_inner=2,
        rng=11,
        forecast=_forecast(0.0),
    )
    second = evaluate_sunday_purchases(
        filt,
        100_000,
        kappa=0.9,
        n_outer=3,
        n_inner=2,
        rng=11,
        forecast=_forecast(0.0),
    )
    assert np.array_equal(filt.configuration_posterior(), weights)
    assert filt.next_slot == 0
    assert first == second


def test_l2_policy_sizes_without_touching_the_live_filter_or_selling_rng() -> None:
    calls: list = []
    policy = BayesianPolicy(
        spacing=SPACING,
        purchase_sizing=True,
        n_purchase_trajectories=2,
        n_purchase_inner=3,
        purchase_seed=4,
        forecast=_forecast(0.0, calls),
    )
    info = _info(n_weeks=4, privileged_pattern=3, privileged_prices=np.arange(12, dtype=np.int64))
    policy.reset(info)
    weights = policy._filter.configuration_posterior().copy()
    rng_state = copy.deepcopy(policy._rng.bit_generator.state)
    action = policy.act(np.zeros(1, dtype=np.float32), info)
    assert action == policy.last_purchase.action
    assert policy.last_purchase is not None
    assert len(calls) == 2
    assert policy.prediction_calls == 0
    assert policy.zero_posterior_events == 0
    assert np.array_equal(policy._filter.configuration_posterior(), weights)
    assert policy._filter.next_slot == 0
    assert policy._rng.bit_generator.state == rng_state

    other = BayesianPolicy(
        spacing=SPACING,
        purchase_sizing=True,
        n_purchase_trajectories=2,
        n_purchase_inner=3,
        purchase_seed=4,
        forecast=_forecast(0.0),
    )
    hidden = _info(n_weeks=4, privileged_pattern=0, privileged_prices=np.full(12, 7, dtype=np.int64))
    other.reset(hidden)
    assert other.act(np.zeros(1, dtype=np.float32), hidden) == action
    assert other.last_purchase.evaluations == policy.last_purchase.evaluations


def test_full_budget_configuration_and_l1_do_not_size() -> None:
    calls: list = []
    full = BayesianPolicy(spacing=SPACING, purchase_sizing=False, forecast=_forecast(1.0, calls))
    full.reset(_info(n_weeks=4))
    assert full.act(np.zeros(1), _info(n_weeks=4)) == 4
    assert calls == []
    assert full.last_purchase is None

    calls.clear()
    level_one = BayesianPolicy(spacing=SPACING, purchase_sizing=True, forecast=_forecast(1.0, calls))
    level_one.reset(_info(n_weeks=1))
    assert level_one.act(np.zeros(1), _info(n_weeks=1)) == 4
    assert calls == []
    assert level_one.last_purchase is None


def test_purchase_sizing_preserves_cross_week_propagation() -> None:
    rng = np.random.default_rng(6)
    previous = 0
    weeks: list[Week] = []
    for _ in range(2):
        week = gen_week(rng, previous)
        previous = int(week.pattern)
        weeks.append(week)
    policy = BayesianPolicy(
        spacing=SPACING,
        purchase_sizing=True,
        n_purchase_trajectories=2,
        n_purchase_inner=1,
        purchase_seed=3,
        forecast=_forecast(0.0),
    )
    reference = BayesianFilter(int(weeks[0].base), spacing=SPACING)
    priors = []
    posteriors = []
    for week_index, week in enumerate(weeks):
        for phase in range(N_SLOTS + 1):
            price = int(week.base) if phase == 0 else int(week.prices[phase - 1])
            info = _info(
                n_weeks=2,
                bells=80_000,
                base=int(week.base),
                phase=phase,
                price=price,
                held=10,
                privileged_pattern=-1,
            )
            info["state"]["week_index"] = week_index
            if week_index == 0 and phase == 0:
                policy.reset(info)
            policy.act(np.zeros(1, dtype=np.float32), info)
            if phase == 0:
                priors.append(policy._filter.pattern_posterior().copy())
            if phase == N_SLOTS:
                posteriors.append(policy._filter.pattern_posterior().copy())
        if week_index == 0:
            for slot, price in enumerate(week.prices):
                reference.observe(slot, int(price))
            week_posterior = reference.pattern_posterior().copy()
            reference.advance_week(int(weeks[1].base))
    assert priors[0] == pytest.approx(initial_pattern_prior())
    assert posteriors[0] == pytest.approx(week_posterior)
    assert priors[1] == pytest.approx(propagate_pattern_prior(posteriors[0]))
    assert priors[1] == pytest.approx(reference.pattern_posterior())
    assert policy.prior_propagations == 1
    assert policy.stationary_recoveries == 0
