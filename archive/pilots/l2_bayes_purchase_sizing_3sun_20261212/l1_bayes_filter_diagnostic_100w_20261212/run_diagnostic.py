"""Diagnostic scoring of the existing Bayesian filter. Does not change it.

The true pattern and unrealized prices are read only by this script, after the
filter or sampler has already produced its output. They are never passed in.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.bayes.decreasing import DEFAULT_GRID_SPACING
from turnip.bayes.filter import BayesianFilter
from turnip.bayes.prediction import expected_maximum, sample_futures
from turnip.eval_sets import build_split_set
from turnip.price_generator import PATTERN_NAMES

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
N_EPISODES = 100
VALIDATION_SEED = 200_001
N_TRAJECTORIES = 512
PREDICTION_SEED = 0
OBSERVATION_COUNTS = (0, 2, 4, 6, 8, 10, 12)
FORECAST_COUNTS = (2, 6, 10)
BIN_WIDTH = 0.2
N_BINS = 5
PRIOR_FINGERPRINT = ROOT / "results" / "eval" / "l1_preliminary_unified_20261212" / "weeks_threshold.csv"


def main() -> None:
    if DEFAULT_GRID_SPACING != 0.0005:
        raise RuntimeError(f"grid spacing changed: {DEFAULT_GRID_SPACING}")

    started = time.perf_counter()
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or eval_set.name != "validation_L1_1w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    if eval_set.n_episodes != N_EPISODES or eval_set.n_weeks != 1:
        raise RuntimeError("refusing to score a set other than 100 one-week episodes")
    _check_fingerprint(eval_set)

    pattern_rows: list[dict] = []
    future_rows: list[dict] = []
    loop_started = time.perf_counter()
    for episode in range(N_EPISODES):
        prices = np.asarray(eval_set.prices[episode, 0], dtype=np.int64)
        true_pattern = int(eval_set.patterns[episode, 0])
        base = int(eval_set.bases[episode, 0])
        # Sunday's base only. The true pattern is not an argument.
        filt = BayesianFilter(base)
        seen = 0
        _record_pattern(pattern_rows, episode, seen, filt, true_pattern)
        for slot in range(12):
            filt.observe(slot, int(prices[slot]))
            seen = slot + 1
            if seen in FORECAST_COUNTS:
                _record_forecast(future_rows, episode, seen, filt, prices)
            if seen in OBSERVATION_COUNTS:
                _record_pattern(pattern_rows, episode, seen, filt, true_pattern)
    elapsed = time.perf_counter() - loop_started

    patterns = pd.DataFrame(pattern_rows)
    futures = pd.DataFrame(future_rows)
    pattern_metrics = _pattern_metrics(patterns)
    future_metrics = _future_metrics(futures)
    calibration = _calibration(patterns)

    patterns.to_csv(OUT / "pattern_predictions.csv", index=False)
    pattern_metrics.to_csv(OUT / "pattern_metrics.csv", index=False)
    futures.to_csv(OUT / "future_predictions.csv", index=False)
    future_metrics.to_csv(OUT / "future_metrics.csv", index=False)
    calibration.to_csv(OUT / "calibration.csv", index=False)
    parameters = {
        "dataset": eval_set.name,
        "split": "validation",
        "scenario_seed": int(eval_set.seed),
        "n_episodes": N_EPISODES,
        "episodes": "first 100 of validation_L1_1w",
        "grid_spacing": DEFAULT_GRID_SPACING,
        "n_trajectories": N_TRAJECTORIES,
        "prediction_seed": PREDICTION_SEED,
        "prediction_seed_note": "Each forecast is drawn from numpy Generator seeded with 0.",
        "tie_break": (
            "When total posterior mass is positive, the predicted pattern is the "
            "smallest pattern id among those whose probability equals the maximum. "
            "numpy.argmax implements that rule. A zero-mass posterior has no "
            "predicted pattern."
        ),
        "brier_score": (
            "Mean over weeks of the sum over the four patterns of "
            "(probability minus one-hot indicator) squared."
        ),
        "accuracy": (
            "Share of weeks with positive posterior mass whose tie-broken mode "
            "equals the true pattern. Zero-mass weeks are excluded from this rate "
            "and counted separately."
        ),
        "mean_true_pattern_probability": (
            "Mean over all scored weeks. A zero posterior contributes zero."
        ),
        "signed_error": "predicted expected future maximum minus the realized future maximum",
        "predictive_interval": (
            "Central 90 percent interval is the 0.05 and 0.95 linear quantiles of "
            "the 512 per-trajectory maxima. Coverage counts a realized maximum "
            "inside the closed interval."
        ),
        "calibration_bins": "five equal-width bins [0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1]",
        "calibration_scope": (
            "Each observation count is tabulated separately. A row's sample count "
            "is the number of week-and-pattern probability assignments in that bin. "
            "The four pattern probabilities from one week are dependent, and "
            "snapshots from the same week are dependent. No confidence interval is reported."
        ),
        "pattern_ids": {str(index): name for index, name in enumerate(PATTERN_NAMES)},
        "true_pattern_passed_to_filter": False,
        "future_prices_passed_to_sampler": False,
        "scoring_runtime_seconds": elapsed,
        "total_runtime_seconds": time.perf_counter() - started,
        "zero_posterior_events": int(patterns["zero_posterior"].sum()),
        "forecasts_skipped_for_zero_posterior": int(futures["forecast_skipped"].sum())
        if len(futures)
        else 0,
    }
    (OUT / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    print(pattern_metrics.to_string(index=False), flush=True)
    print(future_metrics.to_string(index=False), flush=True)
    print(calibration.to_string(index=False), flush=True)
    print(
        f"runtime_scoring={elapsed:.3f} total={parameters['total_runtime_seconds']:.3f}",
        flush=True,
    )


def _check_fingerprint(eval_set) -> None:
    """Confirm these weeks are the prefix of the earlier 500-week validation run."""
    if not PRIOR_FINGERPRINT.is_file():
        return
    prior = pd.read_csv(PRIOR_FINGERPRINT)
    prior = prior[prior["policy"] == "threshold"].sort_values("episode").head(N_EPISODES)
    same_base = np.array_equal(prior["base"].to_numpy(dtype=np.int64), eval_set.bases[:, 0])
    same_pattern = np.array_equal(
        prior["pattern"].to_numpy(dtype=np.int64), eval_set.patterns[:, 0]
    )
    if not (same_base and same_pattern):
        raise RuntimeError("the 100-week set is not the prefix of validation_L1_1w")


def _record_pattern(rows: list[dict], episode: int, seen: int, filt: BayesianFilter, true_pattern: int) -> None:
    posterior = filt.pattern_posterior()
    total = float(posterior.sum())
    zero = total <= 0.0
    if zero:
        predicted = None
        tied = False
    else:
        predicted = int(np.argmax(posterior))
        tied = bool(np.sum(posterior == posterior.max()) > 1)
    rows.append(
        {
            "episode": episode,
            "observation_count": seen,
            "p_fluctuating": float(posterior[0]),
            "p_large_spike": float(posterior[1]),
            "p_decreasing": float(posterior[2]),
            "p_small_spike": float(posterior[3]),
            "p_true": float(posterior[true_pattern]),
            "predicted_pattern": predicted,
            "true_pattern": true_pattern,
            "true_pattern_name": PATTERN_NAMES[true_pattern],
            "true_pattern_positive": bool(posterior[true_pattern] > 0.0),
            "zero_posterior": zero,
            "tie": tied,
        }
    )


def _record_forecast(
    rows: list[dict],
    episode: int,
    seen: int,
    filt: BayesianFilter,
    prices: np.ndarray,
) -> None:
    if filt.impossible:
        rows.append(
            {
                "episode": episode,
                "observation_count": seen,
                "n_remaining_slots": int(12 - filt.next_slot),
                "predicted_expected_maximum": None,
                "actual_maximum": None,
                "absolute_error": None,
                "signed_error": None,
                "interval_low": None,
                "interval_high": None,
                "covered": None,
                "forecast_skipped": True,
            }
        )
        return
    samples = sample_futures(filt, N_TRAJECTORIES, rng=PREDICTION_SEED)
    remaining_prices = prices[filt.next_slot :]
    if samples.shape[1] != remaining_prices.size:
        raise RuntimeError(
            f"episode {episode} after {seen} observations: sampler returned "
            f"{samples.shape[1]} slots and the week has {remaining_prices.size} left"
        )
    actual = int(remaining_prices.max())
    predicted = expected_maximum(samples)
    maxima = samples.max(axis=1).astype(np.float64)
    low, high = np.quantile(maxima, [0.05, 0.95])
    signed = float(predicted) - float(actual)
    rows.append(
        {
            "episode": episode,
            "observation_count": seen,
            "n_remaining_slots": int(samples.shape[1]),
            "predicted_expected_maximum": float(predicted),
            "actual_maximum": actual,
            "absolute_error": abs(signed),
            "signed_error": signed,
            "interval_low": float(low),
            "interval_high": float(high),
            "covered": bool(low <= actual <= high),
            "forecast_skipped": False,
        }
    )


def _pattern_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for count, group in frame.groupby("observation_count", sort=True):
        scored = group.loc[~group["zero_posterior"]]
        if len(scored):
            accuracy = float((scored["predicted_pattern"] == scored["true_pattern"]).mean())
        else:
            accuracy = None
        probabilities = group[
            ["p_fluctuating", "p_large_spike", "p_decreasing", "p_small_spike"]
        ].to_numpy(dtype=np.float64)
        one_hot = np.zeros_like(probabilities)
        one_hot[np.arange(len(group)), group["true_pattern"].to_numpy(dtype=int)] = 1.0
        brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
        rows.append(
            {
                "observation_count": int(count),
                "n_weeks": int(len(group)),
                "n_scored_for_accuracy": int(len(scored)),
                "pattern_identification_accuracy": accuracy,
                "mean_probability_true_pattern": float(group["p_true"].mean()),
                "multiclass_brier_score": brier,
                "zero_posterior_events": int(group["zero_posterior"].sum()),
                "true_pattern_zero_probability": int((~group["true_pattern_positive"]).sum()),
                "ties": int(group["tie"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _future_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for count, group in frame.groupby("observation_count", sort=True):
        used = group.loc[~group["forecast_skipped"]]
        error = used["signed_error"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "observation_count": int(count),
                "n_weeks": int(len(group)),
                "n_forecasts": int(len(used)),
                "n_skipped_zero_posterior": int(group["forecast_skipped"].sum()),
                "mean_predicted_future_maximum": float(used["predicted_expected_maximum"].mean())
                if len(used)
                else None,
                "mean_actual_future_maximum": float(used["actual_maximum"].mean())
                if len(used)
                else None,
                "mean_absolute_error": float(used["absolute_error"].mean()) if len(used) else None,
                "root_mean_squared_error": float(np.sqrt(np.mean(error**2))) if len(used) else None,
                "mean_signed_error": float(error.mean()) if len(used) else None,
                "central_90_coverage": float(used["covered"].mean()) if len(used) else None,
            }
        )
    return pd.DataFrame(rows)


def _calibration(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["p_fluctuating", "p_large_spike", "p_decreasing", "p_small_spike"]
    rows = []
    for count, group in frame.groupby("observation_count", sort=True):
        probabilities = group[columns].to_numpy(dtype=np.float64).reshape(-1)
        truth = np.repeat(group["true_pattern"].to_numpy(dtype=int), 4)
        pattern_ids = np.tile(np.arange(4), len(group))
        occurred = pattern_ids == truth
        bins = np.minimum((probabilities / BIN_WIDTH).astype(int), N_BINS - 1)
        for bin_id in range(N_BINS):
            mask = bins == bin_id
            low = bin_id * BIN_WIDTH
            high = 1.0 if bin_id == N_BINS - 1 else (bin_id + 1) * BIN_WIDTH
            rows.append(
                {
                    "observation_count": int(count),
                    "bin_low": low,
                    "bin_high": high,
                    "bin_label": f"[{low:.1f}, {high:.1f})" if bin_id < N_BINS - 1 else "[0.8, 1]",
                    "n": int(mask.sum()),
                    "mean_predicted_probability": float(probabilities[mask].mean())
                    if mask.any()
                    else None,
                    "observed_pattern_frequency": float(occurred[mask].mean()) if mask.any() else None,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
