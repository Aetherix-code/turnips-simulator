"""B1 selling rule. Forecasts are stubbed except where the real sampler is the point."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.bayes import BayesianFilter, BayesianPolicy
from turnip.bayes.prediction import FutureForecast
from turnip.env import TurnipEnv
from turnip.eval_sets import build_eval_set
from turnip.rollout import run_policy

B0 = 100_000


def _info(phase: int, price: int, *, base: int = 100, held: int = 100) -> dict:
    return {
        "state": {
            "phase": phase,
            "slot": None if phase == 0 else phase - 1,
            "week_index": 0,
            "n_weeks": 1,
            "base": base,
            "price": price,
            "price_ratio": price / base,
            "held": held,
            "bells": B0,
            "week_start_bells": B0,
            "history_ratios": np.zeros(12),
            "history_mask": np.zeros(12),
            "prev_week_ratios": np.zeros(12),
        },
        "privileged": {
            "week_pattern": 2,
            "week_prices": np.full(12, 10_000, dtype=np.int64),
        },
    }


def _forecast(expected_maximum: float):
    calls = {"n": 0, "next_slot": None}

    def forecast(filt, n_trajectories, rng=None):
        del rng
        calls["n"] += 1
        calls["next_slot"] = filt.next_slot
        remaining = max(12 - filt.next_slot, 0)
        columns = max(remaining, 1)
        return FutureForecast(
            samples=np.zeros((n_trajectories, columns), dtype=np.int64),
            expected_prices=np.full(columns, expected_maximum, dtype=np.float64),
            expected_maximum=None if remaining == 0 else float(expected_maximum),
            maximum_std=None if remaining == 0 else 0.0,
        )

    return forecast, calls


def _policy(expected_maximum: float, **kwargs) -> tuple[BayesianPolicy, dict]:
    forecast, calls = _forecast(expected_maximum)
    policy = BayesianPolicy(spacing=0.05, seed=0, forecast=forecast, **kwargs)
    policy.reset(_info(0, 100))
    return policy, calls


def test_sunday_buys_the_full_l1_budget() -> None:
    env = TurnipEnv(level="L1", obs_mode="min", B0=B0)
    week = build_eval_set(n_episodes=1, n_weeks=1, seed=3, name="sunday").episode(0)
    _obs, info = env.reset(options={"weeks": week})
    policy, calls = _policy(1_000.0)
    policy.reset(info)
    action = policy.act(np.zeros(1, dtype=np.float32), info)
    assert action == 4
    assert calls["n"] == 0
    assert policy._filter is not None
    assert policy._filter.next_slot == 0
    _, _, _, _, info = env.step(action)
    base = int(info["state"]["base"])
    assert int(info["state"]["held"]) == B0 // base


def test_waits_when_the_price_is_below_kappa_times_the_future_maximum() -> None:
    policy, calls = _policy(200.0, kappa=0.9)
    assert policy.act(np.zeros(1), _info(0, 100)) == 4
    # 100 >= 0.9 * 200 is false. The current price is already in the filter.
    assert policy.act(np.zeros(1), _info(1, 100, held=80)) == 0
    assert calls["n"] == 1
    assert calls["next_slot"] == 1


def test_sells_when_the_price_clears_kappa_times_the_future_maximum() -> None:
    policy, calls = _policy(100.0, kappa=0.9)
    policy.act(np.zeros(1), _info(0, 100))
    assert policy.act(np.zeros(1), _info(1, 100, held=80)) == 4
    assert calls["n"] == 1
    assert calls["next_slot"] == 1


def test_saturday_sells_without_a_forecast_and_an_empty_inventory_waits() -> None:
    policy, calls = _policy(1.0)
    policy.act(np.zeros(1), _info(0, 100))
    for phase in range(1, 12):
        assert policy.act(np.zeros(1), _info(phase, 100, held=0)) == 0
    assert policy.act(np.zeros(1), _info(12, 100, held=40)) == 4
    assert calls["n"] == 0
    assert policy._filter is not None
    assert policy._filter.next_slot == 12


def test_prices_are_recorded_once_and_still_recorded_after_selling() -> None:
    policy, calls = _policy(50.0)
    policy.act(np.zeros(1), _info(0, 100))
    assert policy.act(np.zeros(1), _info(1, 100, held=80)) == 4
    assert policy.act(np.zeros(1), _info(1, 100, held=80)) == 4
    assert calls["n"] == 1
    assert policy.act(np.zeros(1), _info(2, 110, held=0)) == 0
    assert policy._filter is not None
    assert policy._filter.next_slot == 2

    reference = BayesianFilter(100, spacing=0.05)
    reference.observe(0, 100)
    reference.observe(1, 110)
    assert policy._filter.configuration_posterior() == pytest.approx(
        reference.configuration_posterior()
    )
    assert calls["n"] == 1


def test_reset_starts_a_new_episode_and_repeats_the_same_decisions() -> None:
    first = BayesianPolicy(n_trajectories=8, seed=5, spacing=0.05)
    second = BayesianPolicy(n_trajectories=8, seed=5, spacing=0.05)
    sequence = [(0, 100, 0), (1, 100, 80), (2, 95, 80), (3, 120, 80)]

    def play(policy: BayesianPolicy) -> list[int]:
        actions = []
        for phase, price, held in sequence:
            info = _info(phase, price, held=held)
            if phase == 0:
                policy.reset(info)
            actions.append(policy.act(np.zeros(1), info))
        return actions

    played = play(first)
    assert played == play(second)
    assert play(first) == played
    assert first._filter is not None
    first.reset(_info(0, 90, base=90))
    assert first._filter.base == 90
    assert first._filter.next_slot == 0
    assert not first._filter.impossible


def test_privileged_fields_do_not_change_the_action() -> None:
    public = _info(1, 100, held=80)
    hidden = _info(1, 100, held=80)
    hidden["privileged"] = {
        "week_pattern": 0,
        "week_prices": np.arange(12, dtype=np.int64),
    }

    def decide(info: dict) -> int:
        policy, _calls = _policy(200.0)
        policy.act(np.zeros(1), _info(0, 100))
        return policy.act(np.zeros(1), info)

    assert decide(public) == decide(hidden) == 0


def test_zero_posterior_uses_the_public_ratio_fallback_once() -> None:
    policy, calls = _policy(10_000.0, kappa=0.9)
    policy.act(np.zeros(1), _info(0, 100))
    assert policy.act(np.zeros(1), _info(1, 1, held=80)) == 0
    assert policy.zero_posterior_events == 1
    assert policy.prediction_calls == 0
    assert policy._filter is not None and policy._filter.impossible
    assert calls["n"] == 0
    weights = policy._filter.configuration_posterior().copy()
    assert policy.act(np.zeros(1), _info(2, 100, held=80)) == 4
    assert policy.zero_posterior_events == 1
    assert np.array_equal(policy._filter.configuration_posterior(), weights)
    assert calls["n"] == 0


def test_rollout_buys_the_budget_and_accounts_for_every_turnip() -> None:
    eval_set = build_eval_set(n_episodes=1, n_weeks=1, seed=4, name="bayes_rollout")
    env = TurnipEnv(level="L1", obs_mode="min", B0=B0)
    frame = run_policy(
        env,
        lambda: BayesianPolicy(n_trajectories=8, seed=1, spacing=0.05),
        eval_set,
        policy_name="bayesian_b1_0.90",
    )
    assert len(frame) == 1
    bought = int(frame.loc[0, "bought"])
    assert bought == B0 // int(frame.loc[0, "base"])
    assert int(frame.loc[0, "sold"]) + int(frame.loc[0, "spoiled"]) == bought
    assert frame.loc[0, "policy"] == "bayesian_b1_0.90"
