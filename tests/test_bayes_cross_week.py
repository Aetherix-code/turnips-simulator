"""Cross-week pattern priors for the Bayesian selling policy."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.bayes import BayesianFilter, BayesianPolicy, BayesianPolicyStats
from turnip.bayes.configurations import initial_pattern_prior, propagate_pattern_prior
from turnip.bayes.prediction import FutureForecast
from turnip.env import TurnipEnv
from turnip.eval_sets import build_eval_set
from turnip.price_generator import N_SLOTS, Week, gen_week

SPACING = 0.05


def _forecast(expected_maximum: float):
    def forecast(filt, n_trajectories, rng=None):
        del filt, rng
        return FutureForecast(
            samples=np.zeros((n_trajectories, 1), dtype=np.int64),
            expected_prices=np.full(1, expected_maximum, dtype=np.float64),
            expected_maximum=float(expected_maximum),
            maximum_std=0.0,
        )

    return forecast


def _policy(**kwargs) -> BayesianPolicy:
    forecast = kwargs.pop("forecast", _forecast(10_000.0))
    return BayesianPolicy(spacing=SPACING, seed=0, forecast=forecast, **kwargs)


def _info(
    phase: int,
    price: int,
    base: int,
    *,
    held: int,
    week_index: int,
    n_weeks: int,
    privileged_pattern: int,
    privileged_prices: np.ndarray,
) -> dict:
    return {
        "state": {
            "phase": phase,
            "slot": None if phase == 0 else phase - 1,
            "week_index": week_index,
            "n_weeks": n_weeks,
            "base": base,
            "price": price,
            "price_ratio": price / base,
            "held": held,
            "bells": 100_000,
            "week_start_bells": 100_000,
            "history_ratios": np.zeros(12),
            "history_mask": np.zeros(12),
            "prev_week_ratios": np.zeros(12),
        },
        "privileged": {
            "week_pattern": privileged_pattern,
            "week_prices": privileged_prices,
        },
        "finished_week": {"pattern": privileged_pattern, "prices": privileged_prices},
    }


def _chain(n_weeks: int, seed: int) -> list[Week]:
    rng = np.random.default_rng(seed)
    previous = 0
    weeks = []
    for _ in range(n_weeks):
        week = gen_week(rng, previous)
        previous = int(week.pattern)
        weeks.append(week)
    return weeks


def _same_base_pair() -> tuple[Week, Week]:
    for seed in range(300):
        first, second = _chain(2, seed)
        if int(first.base) != int(second.base):
            continue
        probe = BayesianFilter(int(first.base), spacing=SPACING)
        probe.observe(0, int(first.prices[0]))
        if probe.impossible or all(view is None for view in probe.latent_views()):
            continue
        return first, second
    raise AssertionError("no consecutive weeks shared a base and a live latent")


def _reference(weeks: list[Week]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    filt = BayesianFilter(int(weeks[0].base), spacing=SPACING)
    priors = [filt.pattern_posterior()]
    posteriors = []
    for index, week in enumerate(weeks):
        for slot, price in enumerate(week.prices):
            filt.observe(slot, int(price))
        posteriors.append(filt.pattern_posterior())
        if index + 1 < len(weeks):
            filt.advance_week(int(weeks[index + 1].base))
            priors.append(filt.pattern_posterior())
    return priors, posteriors


def _play(
    policy: BayesianPolicy,
    weeks: list[Week],
    *,
    held_fn,
    privileged_pattern: int,
    privileged_prices: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], bool]:
    priors = []
    posteriors = []
    sunday_actions = []
    saw_latent = False
    for week_index, week in enumerate(weeks):
        for phase in range(N_SLOTS + 1):
            price = int(week.base) if phase == 0 else int(week.prices[phase - 1])
            info = _info(
                phase,
                price,
                int(week.base),
                held=held_fn(week_index, phase),
                week_index=week_index,
                n_weeks=len(weeks),
                privileged_pattern=privileged_pattern,
                privileged_prices=privileged_prices,
            )
            if week_index == 0 and phase == 0:
                policy.reset(info)
            action = policy.act(np.zeros(1, dtype=np.float32), info)
            filt = policy._filter
            assert filt is not None
            if phase == 0:
                sunday_actions.append(action)
                priors.append(filt.pattern_posterior())
                assert filt.next_slot == 0
                assert filt.base == int(week.base)
                assert all(view is None for view in filt.latent_views())
            elif any(view is not None for view in filt.latent_views()):
                saw_latent = True
            if phase == N_SLOTS:
                assert filt.next_slot == N_SLOTS
                posteriors.append(filt.pattern_posterior())
    return priors, posteriors, sunday_actions, saw_latent


def _hold_inventory(_week_index: int, _phase: int) -> int:
    return 80


def test_first_week_starts_from_the_stationary_prior() -> None:
    week = _chain(1, 4)[0]
    policy = _policy()
    priors, posteriors, sunday_actions, _saw = _play(
        policy,
        [week],
        held_fn=_hold_inventory,
        privileged_pattern=-1,
        privileged_prices=np.full(12, -1, dtype=np.int64),
    )
    assert sunday_actions == [4]
    assert priors[0] == pytest.approx(initial_pattern_prior())
    assert policy.prior_propagations == 0
    assert policy.stationary_recoveries == 0
    reference_priors, reference_posteriors = _reference([week])
    assert posteriors[0] == pytest.approx(reference_posteriors[0])
    assert priors[0] == pytest.approx(reference_priors[0])


def test_disabled_propagation_restarts_every_week_from_the_stationary_prior() -> None:
    weeks = _chain(4, 8)
    policy = _policy(propagate_across_weeks=False)
    priors, posteriors, sunday_actions, _saw = _play(
        policy,
        weeks,
        held_fn=_hold_inventory,
        privileged_pattern=-1,
        privileged_prices=np.zeros(12, dtype=np.int64),
    )
    stationary = initial_pattern_prior()
    assert sunday_actions == [4, 4, 4, 4]
    assert policy.prior_propagations == 0
    assert policy.stationary_recoveries == 0
    assert BayesianPolicy().propagate_across_weeks is True
    for prior in priors:
        assert prior == pytest.approx(stationary)
    assert priors[1] != pytest.approx(propagate_pattern_prior(posteriors[0]))
    with pytest.raises(ValueError, match="propagate_across_weeks"):
        BayesianPolicy(propagate_across_weeks="no")  # type: ignore[arg-type]


def test_posterior_propagates_to_the_second_week_and_across_four_weeks() -> None:
    weeks = _chain(4, 8)
    policy = _policy()
    priors, posteriors, sunday_actions, saw_latent = _play(
        policy,
        weeks,
        held_fn=_hold_inventory,
        privileged_pattern=-1,
        privileged_prices=np.zeros(12, dtype=np.int64),
    )
    reference_priors, reference_posteriors = _reference(weeks)
    assert sunday_actions == [4, 4, 4, 4]
    assert saw_latent
    assert policy.prior_propagations == 3
    assert policy.stationary_recoveries == 0
    assert priors[0] == pytest.approx(initial_pattern_prior())
    for index in range(4):
        assert posteriors[index] == pytest.approx(reference_posteriors[index])
        assert priors[index] == pytest.approx(reference_priors[index])
        if index > 0:
            assert priors[index] == pytest.approx(propagate_pattern_prior(posteriors[index - 1]))


def test_identical_base_prices_still_propagate_and_clear_latents() -> None:
    first, second = _same_base_pair()
    assert int(first.base) == int(second.base)
    policy = _policy()
    priors, posteriors, _actions, saw_latent = _play(
        policy,
        [first, second],
        held_fn=_hold_inventory,
        privileged_pattern=3,
        privileged_prices=np.full(12, 10_000, dtype=np.int64),
    )
    assert saw_latent
    assert policy.prior_propagations == 1
    assert priors[1] == pytest.approx(propagate_pattern_prior(posteriors[0]))
    assert not np.allclose(priors[1], initial_pattern_prior())
    assert policy._filter is not None
    assert policy._filter.base == int(second.base)


def test_selling_prices_are_processed_after_the_inventory_is_empty() -> None:
    week = _chain(1, 15)[0]
    policy = _policy(forecast=_forecast(1.0))

    def held(_week_index: int, phase: int) -> int:
        return 80 if phase <= 1 else 0

    _priors, posteriors, sunday_actions, _saw = _play(
        policy,
        [week],
        held_fn=held,
        privileged_pattern=1,
        privileged_prices=np.arange(12, dtype=np.int64),
    )
    assert sunday_actions == [4]
    _reference_priors, reference_posteriors = _reference([week])
    assert posteriors[0] == pytest.approx(reference_posteriors[0])
    assert policy._filter is not None and policy._filter.next_slot == N_SLOTS
    assert policy.prediction_calls == 1


def test_reset_discards_the_previous_episode() -> None:
    weeks = _chain(2, 19)
    policy = _policy()
    _priors, posteriors, _actions, _saw = _play(
        policy,
        weeks,
        held_fn=_hold_inventory,
        privileged_pattern=-1,
        privileged_prices=np.zeros(12, dtype=np.int64),
    )
    assert policy.prior_propagations == 1
    assert not np.allclose(posteriors[1], initial_pattern_prior())
    fresh = _info(
        0,
        int(weeks[0].base),
        int(weeks[0].base),
        held=0,
        week_index=0,
        n_weeks=1,
        privileged_pattern=2,
        privileged_prices=np.full(12, 50, dtype=np.int64),
    )
    policy.reset(fresh)
    assert policy._filter is not None
    assert policy._filter.next_slot == 0
    assert policy._filter.pattern_posterior() == pytest.approx(initial_pattern_prior())
    assert all(view is None for view in policy._filter.latent_views())
    assert policy.prior_propagations == 1
    assert policy.stationary_recoveries == 0


def test_zero_posterior_recovers_from_the_stationary_prior() -> None:
    base = 100
    bad = Week(0, base, np.array([1, *([100] * 11)], dtype=np.int64))
    nxt = Week(0, 110, np.full(12, 100, dtype=np.int64))
    policy = _policy(kappa=0.9, forecast=_forecast(10_000.0))
    actions = []
    recovered = None
    for week_index, week in enumerate((bad, nxt)):
        for phase in range(N_SLOTS + 1):
            price = int(week.base) if phase == 0 else int(week.prices[phase - 1])
            info = _info(
                phase,
                price,
                int(week.base),
                held=80,
                week_index=week_index,
                n_weeks=2,
                privileged_pattern=0,
                privileged_prices=np.zeros(12, dtype=np.int64),
            )
            if week_index == 0 and phase == 0:
                policy.reset(info)
            if week_index == 0 and phase == N_SLOTS:
                assert policy._filter is not None
                assert policy._filter.pattern_posterior() == pytest.approx(np.zeros(4))
                with pytest.raises(ValueError, match="no probability mass"):
                    policy._filter.propagated_pattern_prior()
            actions.append(policy.act(np.zeros(1, dtype=np.float32), info))
            if week_index == 1 and phase == 0:
                assert policy._filter is not None
                recovered = policy._filter.pattern_posterior().copy()
                assert policy._filter.base == 110
                assert policy._filter.next_slot == 0
                assert policy.zero_posterior_events == 1
                assert policy.prediction_calls == 0
                assert policy.stationary_recoveries == 1
                assert policy.prior_propagations == 0
                break
    # Monday's impossible price waits. Tuesday clears kappa times the public base.
    assert actions[1] == 0
    assert actions[2] == 4
    assert recovered is not None
    assert recovered == pytest.approx(initial_pattern_prior())
    assert not np.allclose(recovered, np.full(4, 0.25))


def test_hidden_pattern_and_future_prices_do_not_change_the_posterior() -> None:
    weeks = _chain(2, 23)
    hidden = np.array([week.pattern for week in weeks])
    futures = [week.prices.copy() for week in weeks]
    first = _policy()
    second = _policy()
    priors_a, posteriors_a, actions_a, _saw_a = _play(
        first,
        weeks,
        held_fn=_hold_inventory,
        privileged_pattern=int(hidden[0]),
        privileged_prices=futures[0],
    )
    priors_b, posteriors_b, actions_b, _saw_b = _play(
        second,
        weeks,
        held_fn=_hold_inventory,
        privileged_pattern=int(hidden[1]),
        privileged_prices=np.full(12, 1, dtype=np.int64),
    )
    reference_priors, reference_posteriors = _reference(weeks)
    assert actions_a == actions_b
    for index in range(2):
        assert priors_a[index] == pytest.approx(priors_b[index])
        assert posteriors_a[index] == pytest.approx(posteriors_b[index])
        assert posteriors_a[index] == pytest.approx(reference_posteriors[index])
        assert priors_a[index] == pytest.approx(reference_priors[index])


def test_l1_episodes_do_not_propagate() -> None:
    stats = BayesianPolicyStats()
    policy = _policy(stats=stats, forecast=_forecast(1.0))
    env = TurnipEnv(level="L1", obs_mode="min", B0=100_000)
    eval_set = build_eval_set(n_episodes=2, n_weeks=1, seed=21, name="l1_no_propagation")
    for weeks in eval_set.episodes():
        obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        assert policy._filter is not None
        assert policy._filter.pattern_posterior() == pytest.approx(initial_pattern_prior())
        terminated = truncated = False
        while not (terminated or truncated):
            phase = int(info["state"]["phase"])
            action = policy.act(obs, info)
            if phase == 0:
                assert action == 4
            obs, _reward, terminated, truncated, info = env.step(action)
        assert terminated
        assert not truncated
        assert len(env.week_log) == 1
    assert stats.prior_propagations == 0
    assert stats.stationary_recoveries == 0
