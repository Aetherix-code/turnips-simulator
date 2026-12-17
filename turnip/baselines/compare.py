"""Run the simple baselines on a fixed evaluation set and print a table.

Example
-------
    python -m turnip.baselines.compare --level L1 --split validation
    python -m turnip.baselines.compare --level L2 --n-weeks 4 --n-episodes 500 --sweep
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.baselines import default_policy_factories
from turnip.baselines.threshold import ThresholdPolicy
from turnip.config import ASSUMPTIONS, EnvConfig, save_config
from turnip.env import TurnipEnv
from turnip.eval_sets import EvalSet, build_split_set
from turnip.metrics import add_derived_columns, format_summary_table, summarize_frame
from turnip.rollout import run_policies, run_policy

RESULTS_DIR = Path("results")


def sweep_thresholds(
    env: TurnipEnv,
    eval_set: EvalSet,
    thetas: Sequence[float],
) -> pd.DataFrame:
    """Evaluate :class:`ThresholdPolicy` over a grid of thresholds."""
    rows: list[dict] = []
    for theta in thetas:
        frame = run_policy(
            env,
            lambda t=float(theta): ThresholdPolicy(theta=t),
            eval_set,
            policy_name=f"threshold_{float(theta):.2f}",
        )
        df = add_derived_columns(frame)
        rows.append(
            {
                "theta": float(theta),
                "mean_profit_ratio": float(df["profit_ratio"].mean()),
                "mean_profit_bells": float(df["profit"].mean()),
                "losing_share": float(df["is_loss"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m turnip.baselines.compare``."""
    parser = argparse.ArgumentParser(description="Evaluate the simple baselines.")
    parser.add_argument("--level", default="L1", choices=("L0", "L1", "L2"))
    parser.add_argument("--n-weeks", type=int, default=None, help="weeks per episode (L2)")
    parser.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="also sweep the threshold rule and report the best theta on this split",
    )
    parser.add_argument("--theta-start", type=float, default=1.0)
    parser.add_argument("--theta-stop", type=float, default=3.0)
    parser.add_argument("--theta-step", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=None, help="prefix of the CSV outputs")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random baseline")
    args = parser.parse_args(argv)

    n_weeks = args.n_weeks if args.n_weeks is not None else (4 if args.level == "L2" else 1)
    eval_set = build_split_set(
        args.split,
        level=args.level,
        n_episodes=args.n_episodes,
        n_weeks=n_weeks,
    )
    env_config = EnvConfig(level=args.level, n_weeks=n_weeks)
    env = env_config.to_env()

    print(eval_set.describe())
    print(f"env: level={env.level} n_weeks={env.n_weeks} obs_mode={env.obs_mode} B0={env.B0}\n")

    out_prefix = args.out or RESULTS_DIR / f"baselines_{eval_set.name}"

    best_theta = None
    if args.sweep:
        grid = np.round(np.arange(args.theta_start, args.theta_stop + 1e-9, args.theta_step), 4)
        sweep = sweep_thresholds(env, eval_set, grid)
        path = out_prefix.with_name(out_prefix.name + "_threshold_sweep.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        sweep.to_csv(path, index=False)
        best_theta = float(sweep.loc[sweep["mean_profit_ratio"].idxmax(), "theta"])
        print(f"threshold sweep ({len(grid)} values) -> {path}")
        print(f"best theta on this split: {best_theta:.2f}\n")

    thresholds = (1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0)
    if best_theta is not None and not any(abs(best_theta - t) < 1e-9 for t in thresholds):
        thresholds = thresholds + (best_theta,)

    factories = default_policy_factories(thresholds=thresholds, seed=args.seed)
    frame = run_policies(env, factories, eval_set, verbose=True)
    summary = summarize_frame(frame)

    print("\n" + format_summary_table(summary) + "\n")
    print("profit ratio is profit per turnip divided by the base price; roi = profit / spent;")
    print("CVaR5 is the mean of the worst 5% of weeks (bells).\n")

    path = out_prefix.with_name(out_prefix.name + "_rows.csv")
    summary_path = out_prefix.with_name(out_prefix.name + "_summary.csv")
    config_path = out_prefix.with_name(out_prefix.name + "_config.yaml")
    for target in (path, summary_path, config_path):
        target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    summary.to_csv(summary_path, index=False)
    save_config(
        {
            "level": args.level,
            "n_weeks": n_weeks,
            "split": args.split,
            "eval_set": eval_set.describe(),
            "eval_set_seed": eval_set.seed,
            "thresholds": list(thresholds),
            "best_theta_on_split": best_theta,
            "assumptions": list(ASSUMPTIONS),
        },
        config_path,
    )
    print(f"rows     -> {path}  (not in git: regenerate with this command)")
    print(f"summary  -> {summary_path}")
    print(f"config   -> {config_path}")

    ordered = summary.set_index("policy")["mean_profit_ratio"]
    hindsight = ordered.get("hindsight", float("nan"))
    best_thr = ordered.filter(like="threshold").max()
    best_fixed = ordered.filter(like="fixed_slot").max()
    print("\nquick ordering check (mean profit ratio):")
    print(f"  random        {ordered.get('random', float('nan')):.3f}")
    print(f"  best fixed    {best_fixed:.3f}")
    print(f"  best threshold{best_thr:>7.3f}")
    print(f"  hindsight     {hindsight:>7.3f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
