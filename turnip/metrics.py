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

Episode metrics aggregate a complete multi-week episode into one row.
Bootstrap comparisons of those rows resample episodes, not the weeks inside them.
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
# Episode aggregation (multi-week evaluation)
# --------------------------------------------------------------------------- #

EPISODE_COLUMNS: tuple[str, ...] = (
    "episode",
    "n_weeks",
    "initial_wealth",
    "external_income",
    "terminal_wealth",
    "trading_profit",
    "n_purchase_weeks",
    "average_purchase_fraction",
    "total_bought",
    "total_sold",
    "total_spoiled",
)

_WEEKLY_REQUIRED: tuple[str, ...] = (
    "episode",
    "week_index",
    "wealth_start",
    "wealth_end",
    "profit",
    "bought",
    "spent",
    "sold",
    "spoiled",
)


def _episode_label(policy: object, episode: object) -> str:
    if policy is None:
        return f"episode {episode}"
    return f"policy {policy!r} episode {episode}"


def _require_int(value: object, label: str) -> int:
    number = int(value)  # type: ignore[arg-type]
    if number != value:
        raise ValueError(f"{label} must be an integer bell or count, got {value!r}")
    return number


def aggregate_episodes(frame: pd.DataFrame, *, n_weeks: int) -> pd.DataFrame:
    """Collapse per-week rows into one row per complete episode.

    ``n_weeks`` is required. An episode with a missing week, an extra week, or
    a duplicate ``week_index`` raises ``ValueError``.

    External income is the cash that appears between a week's ending wealth and
    the next week's starting wealth. Trading profit is terminal wealth minus
    initial wealth minus that income, and it must equal the sum of weekly
    ``profit``. The purchase fraction of a week is ``spent / wealth_start``
    when the week starts with cash, and 0 when it does not. The episode value
    is the mean of those weekly fractions.
    """
    if isinstance(n_weeks, bool) or not isinstance(n_weeks, (int, np.integer)):
        raise ValueError("n_weeks must be an integer")
    n_weeks = int(n_weeks)
    if n_weeks < 1:
        raise ValueError(f"n_weeks must be positive, got {n_weeks}")
    missing = [column for column in _WEEKLY_REQUIRED if column not in frame.columns]
    if missing:
        raise ValueError(f"weekly results are missing columns: {missing}")

    has_policy = "policy" in frame.columns
    columns = (["policy"] if has_policy else []) + list(EPISODE_COLUMNS)
    if frame.empty:
        return pd.DataFrame(columns=columns)

    group_keys = ["policy", "episode"] if has_policy else ["episode"]
    rows: list[dict] = []
    for key, group in frame.groupby(group_keys, sort=True):
        key_values = key if isinstance(key, tuple) else (key,)
        policy = key_values[0] if has_policy else None
        episode = key_values[-1]
        label = _episode_label(policy, episode)
        indexes = [int(value) for value in group["week_index"].tolist()]
        if sorted(indexes) != list(range(n_weeks)):
            raise ValueError(
                f"{label} has week indices {indexes}, expected 0..{n_weeks - 1} "
                "with no missing or duplicate weeks"
            )
        ordered = group.sort_values("week_index")
        starts = [_require_int(value, f"{label} wealth_start") for value in ordered["wealth_start"]]
        ends = [_require_int(value, f"{label} wealth_end") for value in ordered["wealth_end"]]
        profits = [_require_int(value, f"{label} profit") for value in ordered["profit"]]
        for week, (start, end, profit) in enumerate(zip(starts, ends, profits, strict=True)):
            if end - start != profit:
                raise ValueError(
                    f"{label} week {week} profit {profit} does not equal the wealth change "
                    f"{end - start}"
                )
        income = sum(starts[week] - ends[week - 1] for week in range(1, n_weeks))
        trading_profit = ends[-1] - starts[0] - income
        if trading_profit != sum(profits):
            raise ValueError(
                f"{label} trading profit {trading_profit} does not equal the sum of "
                f"weekly profits {sum(profits)}"
            )
        bought = [_require_int(value, f"{label} bought") for value in ordered["bought"]]
        spent = [_require_int(value, f"{label} spent") for value in ordered["spent"]]
        fractions: list[float] = []
        for start, spend in zip(starts, spent, strict=True):
            if start == 0:
                if spend != 0:
                    raise ValueError(f"{label} spends {spend} from zero starting wealth")
                fractions.append(0.0)
            else:
                fractions.append(spend / start)
        row = {
            "episode": episode,
            "n_weeks": n_weeks,
            "initial_wealth": starts[0],
            "external_income": income,
            "terminal_wealth": ends[-1],
            "trading_profit": trading_profit,
            "n_purchase_weeks": int(sum(count > 0 for count in bought)),
            "average_purchase_fraction": float(np.mean(fractions)),
            "total_bought": int(sum(bought)),
            "total_sold": int(sum(_require_int(value, f"{label} sold") for value in ordered["sold"])),
            "total_spoiled": int(
                sum(_require_int(value, f"{label} spoiled") for value in ordered["spoiled"])
            ),
        }
        if has_policy:
            row["policy"] = policy
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def summarize_episodes(frame: pd.DataFrame) -> dict[str, float]:
    """Summarize complete episodes. The primary metric is mean terminal wealth.

    ``frame`` is the output of :func:`aggregate_episodes` for one policy.
    Standard deviations use the sample divisor. CVaR is the mean of the worst
    5% of episodes. Purchase frequency is the mean, across episodes, of the
    share of weeks with a purchase.
    """
    if frame.empty:
        raise ValueError("summarize_episodes received no episodes")
    if "policy" in frame.columns and frame["policy"].nunique(dropna=False) > 1:
        raise ValueError("summarize_episodes received more than one policy")
    wealth = frame["terminal_wealth"].to_numpy(dtype=np.float64)
    profit = frame["trading_profit"].to_numpy(dtype=np.float64)
    frequency = frame["n_purchase_weeks"].to_numpy(dtype=np.float64) / frame["n_weeks"].to_numpy(
        dtype=np.float64
    )
    n = int(len(frame))
    return {
        "n_episodes": n,
        "mean_terminal_wealth": float(np.mean(wealth)),
        "median_terminal_wealth": float(np.median(wealth)),
        "sd_terminal_wealth": float(np.std(wealth, ddof=1)) if n > 1 else float("nan"),
        "mean_trading_profit": float(np.mean(profit)),
        "median_trading_profit": float(np.median(profit)),
        "sd_trading_profit": float(np.std(profit, ddof=1)) if n > 1 else float("nan"),
        "losing_episode_share": losing_share(profit),
        "cvar5_trading_profit": cvar(profit, alpha=0.05),
        "cvar5_terminal_wealth": cvar(wealth, alpha=0.05),
        "mean_purchase_frequency": float(np.mean(frequency)),
        "mean_purchase_fraction": float(np.mean(frame["average_purchase_fraction"])),
        "mean_spoiled": float(np.mean(frame["total_spoiled"])),
    }


def paired_episode_difference(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    *,
    column: str = "terminal_wealth",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired difference of complete episodes, ``frame_a`` minus ``frame_b``.

    Both frames must contain exactly the same episode identifiers, each once.
    The bootstrap resamples those paired episode differences. It does not
    resample the weeks inside an episode. ``seed`` fixes the resamples.
    """
    for name, frame in (("first", frame_a), ("second", frame_b)):
        if "episode" not in frame.columns or column not in frame.columns:
            raise ValueError(f"the {name} frame needs 'episode' and {column!r}")
        if frame["episode"].duplicated().any():
            raise ValueError(f"the {name} frame has duplicate episode identifiers")
    episodes_a = set(frame_a["episode"].tolist())
    episodes_b = set(frame_b["episode"].tolist())
    if episodes_a != episodes_b:
        only_a = sorted(episodes_a - episodes_b)
        only_b = sorted(episodes_b - episodes_a)
        raise ValueError(
            "episode identifiers do not match; "
            f"only in the first frame: {only_a}; only in the second frame: {only_b}"
        )
    left = frame_a[["episode", column]].sort_values("episode")
    right = frame_b[["episode", column]].sort_values("episode")
    diff = left[column].to_numpy(dtype=np.float64) - right[column].to_numpy(dtype=np.float64)
    if diff.size == 0 or not np.isfinite(diff).all():
        raise ValueError("paired episode differences must be a non-empty finite sample")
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
