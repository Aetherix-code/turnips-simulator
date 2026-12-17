"""Tune the Bayesian B1 threshold kappa on the validation split (spec 5.2C)."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from turnip.evaluate import build_eval_set, evaluate_reference, score_frame

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results" / "eval" / "bayes_kappa_20261216"
CONFIG = REPO / "configs" / "bayes.yaml"


def _run_one(payload: dict[str, Any]) -> dict[str, Any]:
    level = payload["level"]
    kappa = float(payload["kappa"])
    n_episodes = int(payload["n_episodes"])
    eval_set = build_eval_set(level, "validation", n_episodes=n_episodes)
    reference = "bayesian_b1" if level in {"L0", "L1"} else "bayesian_b"
    frame, _display, _stats = evaluate_reference(
        reference,
        level,
        eval_set,
        policy_name=f"{payload['prefix']}_bayesian_kappa_{kappa:.2f}",
        kappa=kappa,
    )
    _episodes, summary = score_frame(frame, level)
    return {
        "level": level,
        "reference": reference,
        "kappa": kappa,
        "n_episodes": n_episodes,
        "mean_primary": summary["mean_primary"],
        "mean_weekly_trading_profit": summary["mean_weekly_trading_profit"],
        "mean_terminal_wealth": summary["mean_terminal_wealth"],
        "mean_trading_profit": summary["mean_trading_profit"],
        "purchase_frequency": summary["purchase_frequency"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tune kappa for the Bayesian B1 policy.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    kappa_cfg = cfg.get("kappa", {})
    start = float(kappa_cfg.get("grid_start", 0.7))
    stop = float(kappa_cfg.get("grid_stop", 1.0))
    step = float(kappa_cfg.get("grid_step", 0.05))
    grid = np.round(np.arange(start, stop + 1e-9, step), 4)
    episodes = {
        str(key): int(value)
        for key, value in cfg.get("tuning_validation_episodes", {}).items()
    }
    levels = ("L1", "L2_4", "L2_12")
    prefix = {"L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}
    tasks = [
        {
            "level": level,
            "kappa": float(kappa),
            "n_episodes": episodes.get(level, 200 if level == "L1" else 100),
            "prefix": prefix[level],
        }
        for level in levels
        for kappa in grid
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_run_one, task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            rows.append(result)
            print(
                f"KAPPA {result['level']} kappa={result['kappa']:.2f} "
                f"primary={result['mean_primary']:.2f}",
                flush=True,
            )
    frame = pd.DataFrame(rows).sort_values(["level", "kappa"])
    frame.to_csv(args.output_dir / "kappa_sweep.csv", index=False)
    summary: dict[str, Any] = {"grid": [float(value) for value in grid], "levels": {}}
    for level in levels:
        subset = frame[frame["level"] == level]
        if subset.empty:
            continue
        best = subset.loc[subset["mean_primary"].idxmax()]
        summary["levels"][level] = {
            "best_kappa": float(best["kappa"]),
            "best_mean_primary": float(best["mean_primary"]),
            "n_episodes": int(best["n_episodes"]),
            "reference": str(best["reference"]),
            "grid": [
                {
                    "kappa": float(record["kappa"]),
                    "mean_primary": float(record["mean_primary"]),
                }
                for _, record in subset.iterrows()
            ],
        }
    summary["levels"]["L0"] = dict(summary["levels"].get("L1", {}))
    _plot(frame, args.output_dir / "kappa_sweep.png")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"BEST KAPPA {json.dumps(summary['levels'], indent=2)}")
    return 0


def _plot(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, level in zip(axes, ("L1", "L2_4", "L2_12"), strict=True):
        subset = frame[frame["level"] == level].sort_values("kappa")
        if subset.empty:
            continue
        values = subset["mean_primary"].to_numpy(dtype=np.float64)
        best = max(np.max(values), 1e-12)
        ax.plot(subset["kappa"], values / best, marker="o", markersize=3, color="#4c72b0")
        ax.set_title(level)
        ax.set_xlabel("kappa")
        ax.set_ylabel("mean primary / best")
    fig.suptitle("Bayesian B1 validation kappa sweep")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
