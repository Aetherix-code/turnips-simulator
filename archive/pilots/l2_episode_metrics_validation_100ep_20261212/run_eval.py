"""Episode-level evaluation of Threshold and privileged hindsight on L2.

Uses the first 100 episodes of validation_L2_4w. Hindsight sees the week's
prices and is a reference, not a deployable policy. Does not train, load an
RL model, or read the test split.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.config import env_config_for
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, paired_episode_difference, summarize_episodes
from turnip.rollout import run_policies

OUT = Path(__file__).resolve().parent
PREVIOUS = (
    Path(__file__).resolve().parents[1]
    / "l2_log_norm_diagnostic_validation_100ep_20261212"
    / "episode_wealth.csv"
)
N_EPISODES = 100
N_WEEKS = 4
VALIDATION_SEED = 200_004
BOOTSTRAP_SEED = 200_004
N_BOOT = 2_000


def _plain(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def main() -> None:
    started = time.perf_counter()
    targets = ("episodes.csv", "summary.json", "paired.json", "metadata.json", "consistency.csv")
    existing = [name for name in targets if (OUT / name).exists()]
    if existing:
        raise RuntimeError(f"refusing to overwrite {existing}")
    if not PREVIOUS.is_file():
        raise RuntimeError(f"missing previous diagnostic: {PREVIOUS}")

    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    env = env_config_for("L2_4").to_env()
    rollout_started = time.perf_counter()
    weekly = run_policies(
        env,
        {
            "threshold": lambda: ThresholdPolicy(theta=2.0),
            "hindsight_full_buy": HindsightPolicy,
        },
        eval_set,
    )
    rollout_seconds = time.perf_counter() - rollout_started
    episodes = aggregate_episodes(weekly, n_weeks=N_WEEKS)
    summaries = {
        policy: summarize_episodes(group)
        for policy, group in episodes.groupby("policy", sort=True)
    }
    hindsight = episodes[episodes["policy"] == "hindsight_full_buy"]
    threshold = episodes[episodes["policy"] == "threshold"]
    paired = paired_episode_difference(
        hindsight,
        threshold,
        column="terminal_wealth",
        n_boot=N_BOOT,
        seed=BOOTSTRAP_SEED,
    )

    previous = pd.read_csv(PREVIOUS)
    merged = episodes.merge(previous, on=["policy", "episode"], suffixes=("", "_previous"))
    if len(merged) != len(episodes):
        raise RuntimeError(
            f"diagnostic alignment kept {len(merged)} of {len(episodes)} episode rows"
        )
    wealth_match = bool(np.array_equal(merged["terminal_wealth"], merged["terminal_wealth_previous"]))
    profit_match = bool(np.array_equal(merged["trading_profit"], merged["trading_profit_previous"]))
    income_match = bool(np.array_equal(merged["external_income"], merged["income_total"]))
    consistency = pd.DataFrame(
        [
            {
                "terminal_wealth_matches_previous": wealth_match,
                "trading_profit_matches_previous": profit_match,
                "external_income_matches_previous": income_match,
                "n_rows": int(len(merged)),
            }
        ]
    )

    episodes.to_csv(OUT / "episodes.csv", index=False)
    consistency.to_csv(OUT / "consistency.csv", index=False)
    summary_payload = {
        policy: {key: _plain(value) for key, value in metrics.items()}
        for policy, metrics in summaries.items()
    }
    (OUT / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    paired_payload = {
        "comparison": "hindsight_full_buy minus threshold",
        "column": "terminal_wealth",
        "unit": "complete episode",
        "n_boot": N_BOOT,
        "seed": BOOTSTRAP_SEED,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        **{key: _plain(value) for key, value in paired.items()},
    }
    (OUT / "paired.json").write_text(json.dumps(paired_payload, indent=2), encoding="utf-8")
    metadata = {
        "dataset": eval_set.name,
        "split": "validation",
        "scenario_seed": int(eval_set.seed),
        "n_episodes": N_EPISODES,
        "n_weeks": N_WEEKS,
        "env": "L2_4",
        "previous_diagnostic": str(PREVIOUS),
        "bootstrap_resamples": N_BOOT,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "resample_unit": "complete paired episode",
        "policies": [
            {"name": "threshold", "theta": 2.0, "role": "playable"},
            {
                "name": "hindsight_full_buy",
                "role": "privileged reference",
                "deployable": False,
                "note": "Sees the current week's prices. Not a deployable trading policy.",
            },
        ],
        "initial_wealth_values": sorted(int(value) for value in episodes["initial_wealth"].unique()),
        "external_income_values": sorted(
            int(value) for value in episodes["external_income"].unique()
        ),
        "consistency": consistency.iloc[0].to_dict(),
        "rollout_seconds": rollout_seconds,
        "total_runtime_seconds": time.perf_counter() - started,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "gymnasium": version("gymnasium"),
        },
        "rl_models_loaded": False,
        "test_split_accessed": False,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for policy, metrics in summary_payload.items():
        print(
            f"{policy} mean_terminal_wealth={metrics['mean_terminal_wealth']:.1f} "
            f"median={metrics['median_terminal_wealth']:.1f} "
            f"mean_profit={metrics['mean_trading_profit']:.1f} "
            f"losing={metrics['losing_episode_share']:.3f} "
            f"cvar5_profit={metrics['cvar5_trading_profit']:.1f} "
            f"cvar5_wealth={metrics['cvar5_terminal_wealth']:.1f} "
            f"buy_freq={metrics['mean_purchase_frequency']:.3f} "
            f"buy_frac={metrics['mean_purchase_fraction']:.4f} "
            f"spoiled={metrics['mean_spoiled']:.2f}",
            flush=True,
        )
    print(
        f"paired hindsight-threshold mean_diff={paired['mean_diff']:.1f} "
        f"ci=({paired['ci95_lo']:.1f}, {paired['ci95_hi']:.1f}) n={paired['n_pairs']}",
        flush=True,
    )
    print(
        f"consistency wealth={wealth_match} profit={profit_match} income={income_match}",
        flush=True,
    )
    print(f"total_seconds={metadata['total_runtime_seconds']:.3f}", flush=True)
    if not (wealth_match and profit_match and income_match):
        raise RuntimeError("episode metrics do not match the previous L2 diagnostic")


if __name__ == "__main__":
    main()
