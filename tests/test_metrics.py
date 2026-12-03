"""Metric and paired-comparison tests on synthetic frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turnip.metrics import (
    add_derived_columns,
    bootstrap_ci,
    cvar,
    format_summary_table,
    losing_share,
    paired_difference,
    summarize_frame,
    summarize_weeks,
)


def make_frame(profit_ratio: float = 0.5, n: int = 200, policy: str = "p") -> pd.DataFrame:
    """A frame where every week sells ``bought`` turnips at ``base * (1 + profit_ratio)``."""
    base = np.full(n, 100, dtype=np.int64)
    bought = np.full(n, 10, dtype=np.int64)
    spent = bought * base
    revenue = (bought * base * (1.0 + profit_ratio)).astype(np.int64)
    return pd.DataFrame(
        {
            "policy": policy,
            "episode": np.arange(n),
            "week_index": np.zeros(n, dtype=np.int64),
            "pattern": np.zeros(n, dtype=np.int64),
            "base": base,
            "bought": bought,
            "sold": bought,
            "spent": spent,
            "revenue": revenue,
            "profit": revenue - spent,
            "spoiled": np.zeros(n, dtype=np.int64),
            "forced_sold": np.zeros(n, dtype=np.int64),
            "wealth_start": np.full(n, 100_000, dtype=np.int64),
            "wealth_end": 100_000 + revenue - spent,
            "max_price": base * 2,
            "best_slot": np.full(n, 3, dtype=np.int64),
        }
    )


def test_derived_columns() -> None:
    df = add_derived_columns(make_frame(0.5))
    assert df["profit_ratio"].iloc[0] == pytest.approx(0.5)
    assert df["roi"].iloc[0] == pytest.approx(0.5)
    assert df["profit_per_turnip"].iloc[0] == pytest.approx(50.0)
    assert not df["is_loss"].any()
    assert df["hindsight_profit_ratio"].iloc[0] == pytest.approx(1.0)
    assert df["ratio_to_hindsight"].iloc[0] == pytest.approx(0.5)


def test_derived_columns_handle_zero_bought() -> None:
    df = make_frame(0.0, n=3)
    df.loc[0, ["bought", "spent", "revenue", "profit"]] = [0, 0, 0, 0]
    out = add_derived_columns(df)
    assert np.isnan(out["profit_ratio"].iloc[0])
    assert np.isnan(out["roi"].iloc[0])


def test_bootstrap_ci_contains_the_mean() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(loc=0.4, scale=0.2, size=2000)
    lo, hi = bootstrap_ci(values, n_boot=500, seed=1)
    assert lo < values.mean() < hi
    assert hi - lo < 0.05


def test_bootstrap_ci_of_a_constant_is_degenerate() -> None:
    assert bootstrap_ci(np.full(50, 0.3)) == (pytest.approx(0.3), pytest.approx(0.3))


def test_cvar_takes_the_worst_tail() -> None:
    values = np.arange(1, 101)  # 1..100
    assert cvar(values, alpha=0.05) == pytest.approx(3.0)  # mean of 1..5
    assert cvar(values, alpha=0.10) == pytest.approx(5.5)  # mean of 1..10


def test_losing_share() -> None:
    assert losing_share([-1, 1, -2, 3]) == pytest.approx(0.5)
    assert losing_share([]) != losing_share([])  # NaN


def test_summarize_weeks_has_all_columns() -> None:
    summary = summarize_weeks(make_frame(0.55), n_boot=200)
    assert summary["n_weeks"] == 200
    assert summary["mean_profit_ratio"] == pytest.approx(0.55)
    assert summary["losing_share"] == 0.0
    assert summary["mean_max_ratio"] == pytest.approx(2.0)
    assert summary["ci95_profit_ratio_lo"] <= summary["mean_profit_ratio"]


def test_summarize_frame_groups_by_policy() -> None:
    frame = pd.concat([make_frame(0.2, policy="a"), make_frame(0.6, policy="b")])
    summary = summarize_frame(frame, n_boot=200)
    assert list(summary["policy"]) == ["a", "b"]
    assert summary.loc[summary["policy"] == "b", "mean_profit_ratio"].iloc[0] == pytest.approx(0.6)


def test_paired_difference_recovers_a_known_gap() -> None:
    better = make_frame(0.6, policy="better")
    reference = make_frame(0.4, policy="reference")
    result = paired_difference(better, reference)
    assert result["n_pairs"] == 200
    assert result["mean_diff"] == pytest.approx(0.2)
    assert result["share_a_better"] == 1.0
    assert result["ci95_lo"] <= result["mean_diff"] <= result["ci95_hi"]


def test_paired_difference_on_disjoint_weeks_is_empty() -> None:
    a = make_frame(0.5, n=5)
    b = make_frame(0.5, n=5)
    b["episode"] += 100
    result = paired_difference(a, b)
    assert result["n_pairs"] == 0
    assert np.isnan(result["mean_diff"])


def test_format_summary_table_smoke() -> None:
    text = format_summary_table(summarize_frame(make_frame(0.5), n_boot=100))
    assert "policy" in text and "p" in text
