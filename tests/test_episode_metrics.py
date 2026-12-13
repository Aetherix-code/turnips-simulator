"""Episode-level aggregation, summaries, and paired bootstrap tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turnip.metrics import (
    aggregate_episodes,
    bootstrap_ci,
    cvar,
    losing_share,
    paired_episode_difference,
    summarize_episodes,
    summarize_weeks,
)


def _weeks(
    episode: int,
    profits: list[int],
    *,
    income: int = 5_000,
    initial: int = 100_000,
    spent: list[int] | None = None,
    bought: list[int] | None = None,
    sold: list[int] | None = None,
    spoiled: list[int] | None = None,
    policy: str | None = None,
) -> list[dict]:
    rows = []
    wealth = initial
    for week, profit in enumerate(profits):
        start = wealth if week == 0 else wealth + income
        end = start + profit
        row = {
            "episode": episode,
            "week_index": week,
            "wealth_start": start,
            "wealth_end": end,
            "profit": profit,
            "bought": 0 if bought is None else bought[week],
            "spent": 0 if spent is None else spent[week],
            "sold": 0 if sold is None else sold[week],
            "spoiled": 0 if spoiled is None else spoiled[week],
        }
        if policy is not None:
            row["policy"] = policy
        rows.append(row)
        wealth = end
    return rows


def test_four_week_aggregation_income_and_profit() -> None:
    profits = [10_000, -4_000, 0, 2_500]
    frame = pd.DataFrame(
        _weeks(3, profits, spent=[50_000, 0, 20_000, 10_000], bought=[10, 0, 4, 2])
    )
    episode = aggregate_episodes(frame, n_weeks=4).iloc[0]
    assert episode["episode"] == 3
    assert episode["n_weeks"] == 4
    assert episode["initial_wealth"] == 100_000
    assert episode["external_income"] == 15_000
    assert episode["terminal_wealth"] == 100_000 + 15_000 + sum(profits)
    assert episode["trading_profit"] == sum(profits)
    assert episode["trading_profit"] == (
        episode["terminal_wealth"] - episode["initial_wealth"] - episode["external_income"]
    )
    assert episode["n_purchase_weeks"] == 3
    # Starts follow the same income rule as _weeks: 100000, 115000, 116000, 121000.
    fractions = [50_000 / 100_000, 0.0, 20_000 / 116_000, 10_000 / 121_000]
    assert episode["average_purchase_fraction"] == pytest.approx(float(np.mean(fractions)))


def test_episode_with_no_purchases() -> None:
    frame = pd.DataFrame(_weeks(0, [0, 0, 0, 0]))
    episode = aggregate_episodes(frame, n_weeks=4).iloc[0]
    assert episode["n_purchase_weeks"] == 0
    assert episode["average_purchase_fraction"] == 0.0
    assert episode["trading_profit"] == 0
    assert episode["terminal_wealth"] == 115_000
    assert episode["total_bought"] == 0
    assert episode["total_sold"] == 0
    assert episode["total_spoiled"] == 0


def test_episode_with_a_trading_loss() -> None:
    frame = pd.DataFrame(
        _weeks(1, [-20_000, -5_000, 1_000, -1_000], spoiled=[5, 0, 0, 2], sold=[1, 1, 1, 1])
    )
    episode = aggregate_episodes(frame, n_weeks=4).iloc[0]
    assert episode["trading_profit"] == -25_000
    assert episode["terminal_wealth"] == 100_000 + 15_000 - 25_000
    assert episode["total_spoiled"] == 7
    assert episode["total_sold"] == 4


def test_missing_or_duplicate_weeks_are_rejected() -> None:
    complete = pd.DataFrame(_weeks(0, [0, 0, 0, 0]))
    missing = complete.drop(index=2)
    with pytest.raises(ValueError, match="week indices"):
        aggregate_episodes(missing, n_weeks=4)
    duplicate = pd.concat([complete, complete.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="week indices"):
        aggregate_episodes(duplicate, n_weeks=4)


def test_weekly_profit_must_match_the_wealth_change() -> None:
    frame = pd.DataFrame(_weeks(0, [1_000, 0, 0, 0]))
    frame.loc[0, "profit"] = 5
    with pytest.raises(ValueError, match="does not equal the wealth change"):
        aggregate_episodes(frame, n_weeks=4)


def test_episode_summary_cvar_and_losing_share() -> None:
    profits = list(range(-30, 10))
    rows: list[dict] = []
    for episode, profit in enumerate(profits):
        rows.extend(_weeks(episode, [profit, 0, 0, 0], income=0))
    episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=4)
    summary = summarize_episodes(episodes)
    assert summary["n_episodes"] == 40
    assert summary["losing_episode_share"] == pytest.approx(30 / 40)
    assert summary["cvar5_trading_profit"] == pytest.approx(cvar(profits, alpha=0.05))
    assert summary["cvar5_trading_profit"] == pytest.approx(np.mean([-30, -29]))
    assert summary["cvar5_terminal_wealth"] == pytest.approx(
        cvar(episodes["terminal_wealth"], alpha=0.05)
    )
    assert summary["mean_terminal_wealth"] == pytest.approx(100_000 + float(np.mean(profits)))
    assert summary["losing_episode_share"] == pytest.approx(
        losing_share(episodes["trading_profit"])
    )
    assert summary["mean_spoiled"] == 0.0
    assert summary["mean_purchase_frequency"] == 0.0
    assert summary["mean_purchase_fraction"] == 0.0


def test_duplicate_episode_identifiers_are_rejected() -> None:
    left = aggregate_episodes(pd.DataFrame(_weeks(0, [1, 0, 0, 0], income=0)), n_weeks=4)
    doubled = pd.concat([left, left], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate episode"):
        paired_episode_difference(doubled, left, seed=200004)


def test_mismatched_episode_identifiers_are_rejected() -> None:
    left = aggregate_episodes(pd.DataFrame(_weeks(0, [1, 0, 0, 0], income=0)), n_weeks=4)
    right = aggregate_episodes(pd.DataFrame(_weeks(1, [1, 0, 0, 0], income=0)), n_weeks=4)
    with pytest.raises(ValueError, match="do not match"):
        paired_episode_difference(left, right, seed=200004)


def test_paired_bootstrap_resamples_episodes_and_is_reproducible() -> None:
    rows_a: list[dict] = []
    rows_b: list[dict] = []
    gaps = [10_000, -5_000, 0, 25_000]
    for episode, gap in enumerate(gaps):
        rows_a.extend(_weeks(episode, [gap, 0, 0, 0], income=0, policy="a"))
        rows_b.extend(_weeks(episode, [0, 0, 0, 0], income=0, policy="b"))
    episodes = aggregate_episodes(pd.DataFrame(rows_a + rows_b), n_weeks=4)
    first = paired_episode_difference(
        episodes[episodes["policy"] == "a"],
        episodes[episodes["policy"] == "b"],
        n_boot=2000,
        seed=200004,
    )
    second = paired_episode_difference(
        episodes[episodes["policy"] == "a"],
        episodes[episodes["policy"] == "b"],
        n_boot=2000,
        seed=200004,
    )
    assert first == second
    assert first["n_pairs"] == 4
    assert len(rows_a) == 16
    assert first["mean_diff"] == pytest.approx(float(np.mean(gaps)))
    lo, hi = bootstrap_ci(np.asarray(gaps, dtype=np.float64), n_boot=2000, seed=200004)
    assert (first["ci95_lo"], first["ci95_hi"]) == (lo, hi)
    assert lo <= first["mean_diff"] <= hi


def test_existing_weekly_metrics_are_unchanged() -> None:
    week = pd.DataFrame(
        {
            "episode": [0],
            "week_index": [0],
            "base": [100],
            "bought": [10],
            "spent": [1_000],
            "profit": [550],
            "max_price": [200],
        }
    )
    summary = summarize_weeks(week, n_boot=200, seed=0)
    assert summary["n_weeks"] == 1
    assert summary["mean_profit_ratio"] == pytest.approx(0.55)
    assert summary["losing_share"] == 0.0
    assert summary["cvar5_bells"] == pytest.approx(summary["mean_profit_bells"])
