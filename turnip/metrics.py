"""Metrics, confidence intervals and paired comparisons.

All agents are evaluated on the same fixed weeks, so the natural comparison is
**paired** per-week: the difference between two agents on the same week is much
less noisy than the difference of two means (spec section 4.4).

Definitions used everywhere:

``profit``
    Weekly profit in bells: ``revenue - spent`` (spoiled turnips stay a cost).
``profit_ratio``
    ``profit / (bought * base)`` — profit per turnip in units of the base price.
    This is the number the spec's reference table reports as "about 55% per
    turnip" for the best threshold rule and "about 103%" for hindsight.
``roi``
    ``profit / spent`` — return on the bells actually invested that week.
``losing_weeks``
    Share of weeks with ``profit < 0``.
``cvar5``
    Mean of the worst 5% of weekly profits (a signed number, in bells).

Note on weeks without a purchase (possible for the random baseline, whose
Sunday action may be "buy nothing"): ``profit_ratio`` and ``roi`` are
undefined there, so they are ``NaN`` and skipped by ``np.nanmean``, while the
bells-based metrics (``profit``, ``cvar5``, ...) still count those weeks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

KEYS: tuple[str, ...] = ("episode", "week_index")

WEEK_COLUMNS: tuple[str, ...] = (
    "policy",
    "episode",
    "week_index",
    "pattern",
    "base",
    "bought",
    "sold",
    "spent",
    "revenue",
    "profit",
    "spoiled",
    "forced_sold",
    "wealth_start",
    "wealth_end",
    "max_price",
    "best_slot",
)


def add_derived_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``profit_per_turnip``, ``profit_ratio``, ``roi``, ``is_loss``, hindsight columns."""
    df = frame.copy()
    bought = df["bought"].to_numpy(dtype=np.float64)
    base = df["base"].to_numpy(dtype=np.float64)
    spent = df["spent"].to_numpy(dtype=np.float64)
    profit = df["profit"].to_numpy(dtype=np.float64)

    invested = bought * base
    with np.errstate(divide="ignore", invalid="ignore"):
        df["profit_per_turnip"] = np.where(bought > 0, profit / bought, np.nan)
        df["profit_ratio"] = np.where(invested > 0, profit / invested, np.nan)
        df["roi"] = np.where(spent > 0, profit / spent, np.nan)
    df["is_loss"] = profit < 0

    if "max_price" in df.columns:
        max_ratio = df["max_price"].to_numpy(dtype=np.float64) / base
        df["hindsight_profit_ratio"] = max_ratio - 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            df["ratio_to_hindsight"] = np.where(
                df["hindsight_profit_ratio"] > 0,
                df["profit_ratio"] / df["hindsight_profit_ratio"],
                np.nan,
            )
    return df


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``statistic`` over ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1 or n_boot <= 0:
        value = float(statistic(arr))
        return (value, value)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    stats = np.array([statistic(arr[row]) for row in idx], dtype=np.float64)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def cvar(values: Sequence[float] | np.ndarray, *, alpha: float = 0.05) -> float:
    """Mean of the worst ``alpha`` fraction of ``values`` (signed)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * arr.size)))
    return float(np.sort(arr)[:k].mean())


def losing_share(values: Sequence[float] | np.ndarray) -> float:
    """Share of strictly negative values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float((arr < 0).mean())


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def summarize_weeks(
    frame: pd.DataFrame,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """One row of summary statistics for a per-week results frame."""
    df = add_derived_columns(frame) if "profit_ratio" not in frame.columns else frame
    profit = df["profit"].to_numpy(dtype=np.float64)
    profit_ratio = df["profit_ratio"].to_numpy(dtype=np.float64)
    roi = df["roi"].to_numpy(dtype=np.float64)

    lo, hi = bootstrap_ci(profit_ratio, n_boot=n_boot, alpha=alpha, seed=seed)
    lo_p, hi_p = bootstrap_ci(profit, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "n_weeks": int(len(df)),
        "mean_profit_bells": float(np.nanmean(profit)) if len(df) else float("nan"),
        "ci95_profit_bells_lo": lo_p,
        "ci95_profit_bells_hi": hi_p,
        "sd_profit_bells": float(np.nanstd(profit, ddof=1)) if len(df) > 1 else float("nan"),
        "mean_profit_ratio": float(np.nanmean(profit_ratio)) if len(df) else float("nan"),
        "ci95_profit_ratio_lo": lo,
        "ci95_profit_ratio_hi": hi,
        "mean_roi": float(np.nanmean(roi)) if len(df) else float("nan"),
        "losing_share": losing_share(profit),
        "cvar5_bells": cvar(profit, alpha=0.05),
        "mean_max_ratio": float(df["max_price"].div(df["base"]).mean())
        if "max_price" in df
        else float("nan"),
    }


SUMMARY_COLUMNS: tuple[str, ...] = (
    "n_weeks",
    "mean_profit_bells",
    "ci95_profit_bells_lo",
    "ci95_profit_bells_hi",
    "sd_profit_bells",
    "mean_profit_ratio",
    "ci95_profit_ratio_lo",
    "ci95_profit_ratio_hi",
    "mean_roi",
    "losing_share",
    "cvar5_bells",
    "mean_max_ratio",
)


def summarize_frame(
    frame: pd.DataFrame,
    *,
    group_by: str | Iterable[str] = "policy",
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Summarise a results frame per group (``policy`` by default)."""
    df = add_derived_columns(frame) if "profit_ratio" not in frame.columns else frame
    keys = [group_by] if isinstance(group_by, str) else list(group_by)
    grouper = keys[0] if len(keys) == 1 else keys
    rows: list[dict] = []
    for key, group in df.groupby(grouper, sort=True):
        key_values = (key,) if len(keys) == 1 else tuple(key)
        row = dict(zip(keys, key_values, strict=True))
        row.update(summarize_weeks(group, n_boot=n_boot, seed=seed))
        rows.append(row)
    return pd.DataFrame(rows, columns=keys + list(SUMMARY_COLUMNS))


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #


def paired_difference(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    *,
    column: str = "profit_ratio",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired comparison of ``frame_a`` against ``frame_b`` on identical weeks.

    ``frame_b`` is the reference (typically the Bayesian baseline). The result
    contains the mean paired difference ``a - b`` with its 95% CI, and the share
    of weeks in which ``a`` does better.
    """
    a = add_derived_columns(frame_a) if column not in frame_a.columns else frame_a
    b = add_derived_columns(frame_b) if column not in frame_b.columns else frame_b
    merged = a[list(KEYS) + [column]].merge(
        b[list(KEYS) + [column]], on=list(KEYS), suffixes=("_a", "_b"), how="inner"
    )
    diff = (merged[f"{column}_a"] - merged[f"{column}_b"]).to_numpy(dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return {
            "n_pairs": 0,
            "mean_diff": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "share_a_better": float("nan"),
        }
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "n_pairs": int(diff.size),
        "mean_diff": float(diff.mean()),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "share_a_better": float((diff > 0).mean()),
    }


# --------------------------------------------------------------------------- #
# Formatting helpers for the console / the report
# --------------------------------------------------------------------------- #


def format_summary_table(summary: pd.DataFrame) -> str:
    """Pretty-print :func:`summarize_frame` output (profit ratio in percent)."""
    lines = [
        f"{'policy':<26}{'weeks':>7}{'profit/wk':>11}{'ratio':>9}{'95% CI':>18}"
        f"{'roi':>8}{'loss%':>7}{'CVaR5':>10}"
    ]
    for _, row in summary.iterrows():
        ci = f"[{row['ci95_profit_ratio_lo']:.3f},{row['ci95_profit_ratio_hi']:.3f}]"
        lines.append(
            f"{str(row['policy']):<26}{int(row['n_weeks']):>7d}"
            f"{row['mean_profit_bells']:>11.0f}{row['mean_profit_ratio']:>9.3f}{ci:>18}"
            f"{row['mean_roi']:>8.3f}{100 * row['losing_share']:>6.1f}%"
            f"{row['cvar5_bells']:>10.0f}"
        )
    return "\n".join(lines)
