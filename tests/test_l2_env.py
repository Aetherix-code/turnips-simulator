"""Regression checks for the existing four-week L2 environment.

The scenario is hand-built. These tests lock the current accounting and
observation behavior. They do not change it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from turnip import obs as obs_module
from turnip.config import env_config_for
from turnip.env import TurnipEnv
from turnip.price_generator import N_SLOTS, Week

DECISIONS_PER_WEEK = 13
N_WEEKS = 4
N_DECISIONS = DECISIONS_PER_WEEK * N_WEEKS
B0 = 100_000
WEEKLY_INCOME = 5_000
INCOME_TOTAL = WEEKLY_INCOME * (N_WEEKS - 1)


def _week(prices: list[int], pattern: int) -> Week:
    return Week(pattern=pattern, base=100, prices=np.asarray(prices, dtype=np.int64))


def _scenario() -> tuple[list[Week], list[int]]:
    """Four weeks with a known buy, sale, total loss, and partial spoil.

    Week 0 buys the whole budget and sells on Monday.
    Week 1 does the same with the carried cash plus income.
    Week 2 buys everything and lets it spoil.
    Week 3 buys the income-only budget, sells half, and spoils the rest.
    """
    weeks = [
        _week([110 + i for i in range(N_SLOTS)], 0),
        _week([200 + i for i in range(N_SLOTS)], 1),
        _week([90 + i for i in range(N_SLOTS)], 2),
        _week([80 + i for i in range(N_SLOTS)], 3),
    ]
    actions = (
        [4, 4] + [0] * 11
        + [4, 4] + [0] * 11
        + [4] + [0] * 12
        + [4, 2] + [0] * 11
    )
    return weeks, actions


@dataclass
class EpisodeTrace:
    env: TurnipEnv
    rewards: list[float]
    truncated: list[bool]
    terminated: list[bool]
    decision_obs: list[np.ndarray]
    decision_info: list[dict]
    final_obs: np.ndarray
    final_info: dict


def _play(obs_mode: str) -> EpisodeTrace:
    config = env_config_for("L2_4")
    env = TurnipEnv(
        level=config.level,
        n_weeks=config.n_weeks,
        B0=config.B0,
        weekly_income=config.weekly_income,
        obs_mode=obs_mode,
        risk_mode=config.risk_mode,
        auto_liquidate_last_slot=config.auto_liquidate_last_slot,
        reward_scale=config.reward_scale,
    )
    weeks, actions = _scenario()
    obs, info = env.reset(options={"weeks": weeks})
    decision_obs: list[np.ndarray] = []
    decision_info: list[dict] = []
    rewards: list[float] = []
    terminated_flags: list[bool] = []
    truncated_flags: list[bool] = []
    for action in actions:
        decision_obs.append(np.asarray(obs, dtype=np.float32).copy())
        decision_info.append(info)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
    return EpisodeTrace(
        env=env,
        rewards=rewards,
        truncated=truncated_flags,
        terminated=terminated_flags,
        decision_obs=decision_obs,
        decision_info=decision_info,
        final_obs=np.asarray(obs, dtype=np.float32).copy(),
        final_info=info,
    )


def test_l2_4_configuration() -> None:
    config = env_config_for("L2_4")
    assert config.level == "L2"
    assert config.n_weeks == N_WEEKS
    assert config.B0 == B0
    assert config.weekly_income == WEEKLY_INCOME
    assert config.risk_mode == "neutral"
    assert config.auto_liquidate_last_slot is False
    assert config.obs_mode == "min"


def test_l2_4_episode_length_and_weekly_boundaries() -> None:
    trace = _play("min")
    assert len(trace.rewards) == N_DECISIONS
    assert len(trace.decision_info) == N_DECISIONS
    assert trace.truncated == [False] * N_DECISIONS
    assert trace.terminated[:-1] == [False] * (N_DECISIONS - 1)
    assert trace.terminated[-1] is True

    for week in range(N_WEEKS):
        sunday = trace.decision_info[week * DECISIONS_PER_WEEK]
        saturday = trace.decision_info[week * DECISIONS_PER_WEEK + N_SLOTS]
        assert sunday["state"]["week_index"] == week
        assert sunday["state"]["phase"] == 0
        assert saturday["state"]["week_index"] == week
        assert saturday["state"]["phase"] == N_SLOTS

    for boundary in (13, 26, 39):
        assert trace.terminated[boundary - 1] is False
        state = trace.decision_info[boundary]["state"]
        assert state["week_index"] == boundary // DECISIONS_PER_WEEK
        assert state["phase"] == 0


def test_l2_4_cash_carry_inventory_and_spoilage() -> None:
    trace = _play("min")
    expected_sunday_bells = [100_000, 115_000, 235_000, 5_000]
    for week, bells in enumerate(expected_sunday_bells):
        state = trace.decision_info[week * DECISIONS_PER_WEEK]["state"]
        assert state["held"] == 0
        assert state["bells"] == bells

    records = trace.env.week_log
    assert [record["wealth_start"] for record in records] == expected_sunday_bells
    assert [record["wealth_end"] for record in records] == [110_000, 230_000, 0, 2_000]
    for week in range(1, N_WEEKS):
        assert records[week]["wealth_start"] == records[week - 1]["wealth_end"] + WEEKLY_INCOME

    assert [record["bought"] for record in records] == [1000, 1150, 2350, 50]
    assert [record["sold"] for record in records] == [1000, 1150, 0, 25]
    assert [record["spoiled"] for record in records] == [0, 0, 2350, 25]
    assert [record["forced_sold"] for record in records] == [0, 0, 0, 0]
    assert [record["profit"] for record in records] == [10_000, 115_000, -235_000, -3_000]
    for record in records:
        assert record["wealth_end"] - record["wealth_start"] == record["profit"]


def test_l2_4_neutral_reward_identity() -> None:
    trace = _play("min")
    summary = trace.env.episode_summary()
    trading_profit = sum(record["profit"] for record in trace.env.week_log)
    rhs = summary["final_wealth"] - trace.env.B0 - summary["income_total"]

    assert summary["income_total"] == INCOME_TOTAL
    assert summary["final_wealth"] == 2_000
    assert summary["total_profit"] == trading_profit == rhs == -113_000
    assert sum(trace.rewards) * trace.env.B0 == pytest.approx(rhs)
    assert trace.rewards[0] == pytest.approx(-1.0)
    assert trace.rewards[1] == pytest.approx(1.1)
    assert trace.rewards[2:13] == pytest.approx([0.0] * 11)


def test_l2_4_week_fraction_and_price_history() -> None:
    trace = _play("hist")
    layout = obs_module.obs_layout("hist", "L2")
    weeks, _actions = _scenario()

    for decision, info in enumerate(trace.decision_info):
        week = decision // DECISIONS_PER_WEEK
        fraction = trace.decision_obs[decision][layout["week_fraction"]][0]
        assert fraction == pytest.approx(week / (N_WEEKS - 1))
        assert info["state"]["week_index"] == week

    for week in range(1, N_WEEKS):
        obs = trace.decision_obs[week * DECISIONS_PER_WEEK]
        state = trace.decision_info[week * DECISIONS_PER_WEEK]["state"]
        expected = weeks[week - 1].prices / 100.0
        assert np.allclose(state["prev_week_ratios"], expected)
        assert np.allclose(obs[layout["prev_week_ratios"]], expected)
        assert np.all(state["history_ratios"] == 0.0)
        assert np.all(state["history_mask"] == 0.0)
        assert np.allclose(obs[layout["history_ratios"]], 0.0)
        assert np.allclose(obs[layout["history_mask"]], 0.0)

    first_sunday = trace.decision_info[0]["state"]
    assert np.all(first_sunday["prev_week_ratios"] == 0.0)
    assert np.all(first_sunday["history_ratios"] == 0.0)

    after_monday = trace.decision_info[2]["state"]
    assert after_monday["history_ratios"][0] == pytest.approx(1.1)
    assert after_monday["history_mask"][0] == 1.0
    assert np.all(after_monday["history_ratios"][1:] == 0.0)
    assert np.all(after_monday["history_mask"][1:] == 0.0)


def test_l2_log_view_does_not_change_reward_or_wealth() -> None:
    """The log features are a view. Bells, profit, and the neutral return stay put."""
    trace = _play("min")
    hist = _play("hist")
    assert trace.rewards == pytest.approx(hist.rewards)
    summary = trace.env.episode_summary()
    trading_profit = sum(record["profit"] for record in trace.env.week_log)
    rhs = summary["final_wealth"] - B0 - INCOME_TOTAL
    assert summary["final_wealth"] == 2_000
    assert trading_profit == rhs == -113_000
    assert sum(trace.rewards) * B0 == pytest.approx(rhs)

    layout = obs_module.obs_layout("min", "L2")
    sunday = trace.decision_obs[0]
    after_buy = trace.decision_obs[1]
    assert sunday[layout["wealth_scaled"]][0] == np.float32(np.log1p(1.0))
    assert sunday[layout["inventory_ratio"]][0] == np.float32(0.0)
    assert after_buy[layout["wealth_scaled"]][0] == np.float32(0.0)
    assert after_buy[layout["inventory_ratio"]][0] == np.float32(np.log1p(1.0))
    assert trace.decision_info[1]["state"]["bells"] == 0
    assert trace.decision_info[1]["state"]["held"] == 1000

    min_layout = layout
    hist_layout = obs_module.obs_layout("hist", "L2")
    for left, right in zip(trace.decision_obs, hist.decision_obs, strict=True):
        assert left[min_layout["wealth_scaled"]] == right[hist_layout["wealth_scaled"]]
        assert left[min_layout["inventory_ratio"]] == right[hist_layout["inventory_ratio"]]


def test_l2_4_terminal_observation() -> None:
    trace = _play("hist")
    layout = obs_module.obs_layout("hist", "L2")
    weeks, _actions = _scenario()
    info = trace.final_info
    state = info["state"]

    assert trace.terminated[-1] is True
    assert trace.truncated[-1] is False
    assert "episode" in info
    assert info["episode"]["n_weeks"] == N_WEEKS
    assert state["week_index"] == N_WEEKS - 1
    assert state["phase"] == N_SLOTS + 1
    assert state["held"] == 0
    assert state["bells"] == 2_000
    assert trace.env.observation_space.contains(trace.final_obs)
    assert trace.final_obs[layout["week_fraction"]][0] == pytest.approx(1.0)
    # No fifth week starts, so the finished week's prices stay in the history.
    # The next-week clear happens only inside the transition to a new Sunday.
    finished = weeks[-1].prices / 100.0
    assert np.allclose(state["history_ratios"], finished)
    assert np.allclose(state["prev_week_ratios"], finished)
    assert np.all(state["history_mask"] == 1.0)
