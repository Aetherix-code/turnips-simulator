"""Selling-only diagnostic: purchase, length, reward identity, observation isolation."""

from __future__ import annotations

import numpy as np

from turnip.env import TurnipEnv
from turnip.price_generator import Week
from turnip.selling_only import BUY_ALL, SellingOnlyEnv

B0 = 100_000
BASE = 100
PROFITABLE_PRICES = [150, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80]


def week_of(prices, *, base: int = BASE, pattern: int = 0) -> Week:
    return Week(pattern=pattern, base=base, prices=np.asarray(prices, dtype=np.int64))


def make_env() -> TurnipEnv:
    return TurnipEnv(
        level="L1",
        n_weeks=1,
        obs_mode="min",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )


def make_wrapper() -> SellingOnlyEnv:
    return SellingOnlyEnv(make_env())


def test_buy_sell_and_wait_rewards_sum_to_profit_over_scale() -> None:
    """The unmodified environment: buy is negative, sell is positive, wait is zero."""
    env = make_env()
    week = week_of(PROFITABLE_PRICES)
    env.reset(options={"weeks": [week]})

    _, buy_reward, _, _, buy_info = env.step(BUY_ALL)
    _, sell_reward, _, _, _ = env.step(4)
    wait_rewards = []
    terminated = False
    for _ in range(11):
        _, reward, terminated, _, _ = env.step(0)
        wait_rewards.append(reward)

    assert buy_info["state"]["held"] == 1000
    assert buy_reward == -1.0
    assert sell_reward == 1.5
    assert wait_rewards == [0.0] * 11
    assert terminated
    profit = env.week_log[-1]["profit"]
    assert profit == 50_000
    assert buy_reward + sell_reward + sum(wait_rewards) == profit / env.reward_scale


def test_waiting_with_inventory_spoils_and_keeps_the_purchase_loss() -> None:
    env = make_env()
    env.reset(options={"weeks": [week_of(PROFITABLE_PRICES)]})
    _, buy_reward, _, _, _ = env.step(BUY_ALL)
    rewards = [buy_reward]
    terminated = False
    while not terminated:
        _, reward, terminated, _, _ = env.step(0)
        rewards.append(reward)
    record = env.week_log[-1]
    assert rewards == [-1.0] + [0.0] * 12
    assert record["sold"] == 0
    assert record["spoiled"] == 1000
    assert record["profit"] == -100_000
    assert sum(rewards) == record["profit"] / env.reward_scale


def test_wrapper_buys_the_full_budget_and_starts_on_monday() -> None:
    env = make_wrapper()
    obs, info = env.reset(options={"weeks": [week_of(PROFITABLE_PRICES)]})
    state = info["state"]
    assert state["phase"] == 1
    assert state["held"] == 1000
    assert info["last_action"] == BUY_ALL
    assert obs.shape == (17,)
    assert obs[0] == 0.0
    assert obs[1] == 1.0
    assert env.action_space.n == 5


def test_wrapper_episode_lasts_twelve_selling_steps() -> None:
    env = make_wrapper()
    env.reset(options={"weeks": [week_of(PROFITABLE_PRICES)]})
    steps = 0
    terminated = False
    while not terminated:
        _, _, terminated, truncated, _ = env.step(0)
        steps += 1
        assert not truncated
        assert steps <= 12
    assert steps == 12


def test_wrapper_reward_includes_the_sunday_purchase_once() -> None:
    weeks = [week_of(PROFITABLE_PRICES)]
    raw = make_env()
    raw.reset(options={"weeks": weeks})
    _, buy_reward, _, _, _ = raw.step(BUY_ALL)
    raw_sell_rewards = []
    terminated = False
    while not terminated:
        _, reward, terminated, _, _ = raw.step(4 if len(raw_sell_rewards) == 0 else 0)
        raw_sell_rewards.append(reward)

    wrapped = make_wrapper()
    wrapped.reset(options={"weeks": weeks})
    wrapped_rewards = []
    terminated = False
    while not terminated:
        action = 4 if len(wrapped_rewards) == 0 else 0
        _, reward, terminated, _, _ = wrapped.step(action)
        wrapped_rewards.append(reward)

    assert len(wrapped_rewards) == 12
    assert wrapped_rewards[0] == buy_reward + raw_sell_rewards[0]
    assert wrapped_rewards[1:] == raw_sell_rewards[1:]
    assert sum(wrapped_rewards) == sum([buy_reward, *raw_sell_rewards])
    assert wrapped.week_log[-1]["profit"] == raw.week_log[-1]["profit"] == 50_000
    assert sum(wrapped_rewards) == wrapped.week_log[-1]["profit"] / B0


def test_monday_observation_hides_later_prices_and_the_pattern() -> None:
    shared = [120, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]
    early = week_of([*shared, 90], pattern=0)
    later = week_of([*shared, 400], pattern=3)
    env = make_wrapper()
    obs_early, info_early = env.reset(options={"weeks": [early]})
    obs_later, info_later = env.reset(options={"weeks": [later]})

    raw = make_env()
    raw_obs, _ = raw.reset(options={"weeks": [early]})
    raw_obs, _, _, _, raw_info = raw.step(BUY_ALL)

    assert np.array_equal(obs_early, obs_later)
    assert np.array_equal(obs_early, raw_obs)
    assert "privileged" not in info_early
    assert "privileged" not in info_later
    assert raw_info["privileged"]["week_pattern"] == 0
    assert int(raw_info["privileged"]["week_prices"][-1]) == 90
    assert int(env.unwrapped._weeks[-1].prices[-1]) == 400
    assert int(env.unwrapped._weeks[-1].pattern) == 3


def make_hist_env() -> TurnipEnv:
    return TurnipEnv(
        level="L1",
        n_weeks=1,
        obs_mode="hist",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )


def test_hist_wrapper_reward_still_sums_to_profit_over_scale() -> None:
    """History features do not change the purchase, the sale, or the reward."""
    weeks = [week_of(PROFITABLE_PRICES)]
    raw = make_hist_env()
    raw.reset(options={"weeks": weeks})
    _, buy_reward, _, _, _ = raw.step(BUY_ALL)
    raw_rewards = [buy_reward]
    terminated = False
    while not terminated:
        action = 4 if len(raw_rewards) == 1 else 0
        _, reward, terminated, _, _ = raw.step(action)
        raw_rewards.append(reward)

    wrapped = SellingOnlyEnv(make_hist_env())
    obs, info = wrapped.reset(options={"weeks": weeks})
    assert obs.shape == (41,)
    assert "privileged" not in info
    wrapped_rewards = []
    terminated = False
    while not terminated:
        action = 4 if not wrapped_rewards else 0
        _, reward, terminated, _, _ = wrapped.step(action)
        wrapped_rewards.append(reward)

    assert len(wrapped_rewards) == 12
    assert wrapped_rewards[0] == raw_rewards[0] + raw_rewards[1]
    assert wrapped_rewards[1:] == raw_rewards[2:]
    assert sum(wrapped_rewards) == sum(raw_rewards)
    assert wrapped.week_log[-1]["profit"] == raw.week_log[-1]["profit"] == 50_000
    assert sum(wrapped_rewards) == wrapped.week_log[-1]["profit"] / B0


def test_hist_monday_observation_hides_later_prices_and_the_pattern() -> None:
    shared = [120, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]
    early = week_of([*shared, 90], pattern=0)
    later = week_of([*shared, 400], pattern=3)
    env = SellingOnlyEnv(make_hist_env())
    obs_early, info_early = env.reset(options={"weeks": [early]})
    obs_later, info_later = env.reset(options={"weeks": [later]})

    raw = make_hist_env()
    raw_obs, _ = raw.reset(options={"weeks": [early]})
    raw_obs, _, _, _, raw_info = raw.step(BUY_ALL)

    assert obs_early.shape == (41,)
    assert np.array_equal(obs_early, obs_later)
    assert np.array_equal(obs_early, raw_obs)
    assert "privileged" not in info_early
    assert "privileged" not in info_later
    assert "week_prices" not in info_early
    assert raw_info["privileged"]["week_pattern"] == 0
    assert int(raw_info["privileged"]["week_prices"][-1]) == 90
    assert int(env.unwrapped._weeks[-1].prices[-1]) == 400
    assert int(env.unwrapped._weeks[-1].pattern) == 3


def make_l2_env(obs_mode: str = "min") -> TurnipEnv:
    return TurnipEnv(
        level="L2",
        n_weeks=4,
        B0=B0,
        weekly_income=5_000,
        obs_mode=obs_mode,
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )


def four_weeks(prices, *, base: int = BASE, pattern: int = 0) -> list[Week]:
    return [week_of(prices, base=base, pattern=pattern) for _ in range(4)]


def _play(env: SellingOnlyEnv, weeks, action_for) -> tuple[list[float], list[dict]]:
    """Return rewards and the public info seen before each agent decision."""
    _obs, info = env.reset(options={"weeks": weeks})
    rewards: list[float] = []
    seen: list[dict] = []
    terminated = truncated = False
    while not (terminated or truncated):
        seen.append(info)
        action = action_for(info, len(rewards))
        _obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        assert not truncated
    return rewards, seen


def test_l2_selling_episode_has_48_decisions_and_four_purchases() -> None:
    env = SellingOnlyEnv(make_l2_env())
    _rewards, seen = _play(env, four_weeks([100] * 12), lambda _info, _index: 0)

    assert len(seen) == 48
    assert len(env.week_log) == 4
    assert [int(row["week_index"]) for row in env.week_log] == [0, 1, 2, 3]
    for index, info in enumerate(seen):
        assert "privileged" not in info
        assert int(info["state"]["phase"]) != 0
        assert int(info["state"]["week_index"]) == index // 12
        if index % 12 == 0:
            assert int(info["state"]["phase"]) == 1
            assert info["last_action"] == BUY_ALL


def test_l2_integer_purchases_income_carry_and_spoilage() -> None:
    """Hold every week. Action 4 buys bells // base, and the remainder carries."""
    base = 90
    env = SellingOnlyEnv(make_l2_env())
    rewards, _seen = _play(env, four_weeks([80] * 12, base=base), lambda _info, _index: 0)

    expected_starts = [100_000, 5_010, 5_060, 5_020]
    expected_bought = [1_111, 55, 56, 55]
    expected_ends = [10, 60, 20, 70]
    for row, start, bought, end in zip(
        env.week_log, expected_starts, expected_bought, expected_ends, strict=True
    ):
        assert row["wealth_start"] == start
        assert row["bought"] == bought == row["spoiled"]
        assert row["spent"] == bought * base
        assert row["sold"] == 0
        assert row["profit"] == -(bought * base)
        assert row["wealth_end"] == end
    summary = env.unwrapped.episode_summary()
    assert summary["income_total"] == 15_000
    assert summary["final_wealth"] == 70
    assert summary["total_profit"] == 70 - B0 - 15_000
    assert summary["total_spoiled"] == sum(expected_bought)
    assert env.unwrapped.reward_scale == B0
    assert sum(rewards) * B0 == summary["final_wealth"] - B0 - summary["income_total"]


def test_l2_purchase_reward_is_carried_to_the_next_monday() -> None:
    weeks = four_weeks([150, *([100] * 11)], base=100)
    raw = make_l2_env()
    raw.reset(options={"weeks": weeks})
    raw_rewards: list[float] = []
    info = raw._info()
    terminated = False
    while not terminated:
        phase = int(info["state"]["phase"])
        action = 4 if phase in (0, 1) else 0
        _obs, reward, terminated, _truncated, info = raw.step(action)
        raw_rewards.append(float(reward))

    wrapped = SellingOnlyEnv(make_l2_env())
    wrapped_rewards, _seen = _play(
        wrapped,
        weeks,
        lambda info, _index: 4 if int(info["state"]["phase"]) == 1 else 0,
    )

    assert len(raw_rewards) == 52
    assert len(wrapped_rewards) == 48
    for week in range(4):
        buy = raw_rewards[week * 13]
        sells = raw_rewards[week * 13 + 1 : week * 13 + 13]
        assert wrapped_rewards[week * 12] == buy + sells[0]
        assert wrapped_rewards[week * 12 + 1 : week * 12 + 12] == sells[1:]
    assert sum(wrapped_rewards) == sum(raw_rewards)
    summary = wrapped.unwrapped.episode_summary()
    trading = summary["final_wealth"] - B0 - summary["income_total"]
    assert summary["total_profit"] == trading
    # The original reward divides each cash flow by B0 in float. The wrapper
    # adds those same values, so the scaled sum matches the integer profit
    # up to that rounding, not by a second copy of a purchase.
    assert abs(sum(wrapped_rewards) * B0 - trading) < 1e-6
    assert summary["total_profit"] == raw.episode_summary()["total_profit"]
    assert [row["spoiled"] for row in wrapped.week_log] == [0, 0, 0, 0]


def test_l2_min_and_hist_observations_hide_future_prices() -> None:
    shared = [120, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]
    week0 = week_of([100] * 12, base=100)
    early_week1 = week_of([*shared, 90], pattern=0)
    later_week1 = week_of([*shared, 400], pattern=3)
    for obs_mode, dimension in (("min", 18), ("hist", 54)):
        early_weeks = [week0, early_week1, week0, week0]
        later_weeks = [week0, later_week1, week0, week0]
        early_obs = _monday_of_week_1(SellingOnlyEnv(make_l2_env(obs_mode)), early_weeks)
        later_obs = _monday_of_week_1(SellingOnlyEnv(make_l2_env(obs_mode)), later_weeks)
        assert early_obs.shape == (dimension,)
        assert np.array_equal(early_obs, later_obs)
        final_info = _finish_info(SellingOnlyEnv(make_l2_env(obs_mode)), early_weeks)
        assert "privileged" not in final_info
        assert "patterns" not in final_info["episode"]
        assert "prices" not in final_info["episode"]["weekly"][-1]


def _monday_of_week_1(env: SellingOnlyEnv, weeks) -> np.ndarray:
    obs, info = env.reset(options={"weeks": weeks})
    assert "privileged" not in info
    terminated = False
    for _ in range(12):
        obs, _reward, terminated, truncated, info = env.step(0)
        assert not terminated
        assert not truncated
        assert "privileged" not in info
    assert int(info["state"]["phase"]) == 1
    assert int(info["state"]["week_index"]) == 1
    assert info["last_action"] == BUY_ALL
    return obs


def _finish_info(env: SellingOnlyEnv, weeks) -> dict:
    _obs, info = env.reset(options={"weeks": weeks})
    terminated = False
    while not terminated:
        _obs, _reward, terminated, truncated, info = env.step(0)
        assert not truncated
    return info


def test_l2_recurrent_state_persists_across_weekly_boundaries() -> None:
    from turnip.agents.ppo_recurrent import (
        RecurrentPPOPolicy,
        assert_predict_integrity,
        build_recurrent_ppo,
    )

    weeks = four_weeks([100] * 12)
    model = build_recurrent_ppo(SellingOnlyEnv(make_l2_env()), seed=42)
    recorded: list[dict] = []
    env = SellingOnlyEnv(make_l2_env())
    obs, info = env.reset(options={"weeks": weeks})
    policy = RecurrentPPOPolicy(model, trace=recorded)
    policy.reset(info)
    phases: list[int] = []
    week_indexes: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        phases.append(int(info["state"]["phase"]))
        week_indexes.append(int(info["state"]["week_index"]))
        action = policy.act(obs, info)
        obs, _reward, terminated, truncated, info = env.step(action)
    assert len(recorded) == 48
    assert bool(recorded[0]["episode_start"][0]) is True
    assert recorded[0]["in_state"] is None
    assert all(bool(call["episode_start"][0]) is False for call in recorded[1:])
    for boundary, week_index in ((12, 1), (24, 2), (36, 3)):
        assert phases[boundary] == 1
        assert week_indexes[boundary] == week_index
        assert recorded[boundary]["in_state"] is not None
        assert _trees_equal(recorded[boundary]["in_state"], recorded[boundary - 1]["out_state"])
        flat = np.concatenate([part.ravel() for part in _flatten(recorded[boundary]["in_state"])])
        assert not np.allclose(flat, 0.0)
    obs, info = env.reset(options={"weeks": weeks})
    policy.reset(info)
    policy.act(obs, info)
    assert bool(recorded[-1]["episode_start"][0]) is True
    assert recorded[-1]["in_state"] is None
    assert_predict_integrity(model)


def _flatten(state) -> list[np.ndarray]:
    if isinstance(state, tuple):
        arrays: list[np.ndarray] = []
        for part in state:
            arrays.extend(_flatten(part))
        return arrays
    return [np.asarray(state)]


def _trees_equal(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return all(
        np.array_equal(a, b) for a, b in zip(_flatten(left), _flatten(right), strict=True)
    )
