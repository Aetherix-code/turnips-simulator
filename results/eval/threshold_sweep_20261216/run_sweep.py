"""Select the threshold rule's theta on the validation split (spec 5.1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turnip.agents.ppo import make_train_env
from turnip.baselines.compare import sweep_thresholds
from turnip.eval_sets import build_split_set

ROOT = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[3]


def main() -> int:
    eval_set = build_split_set(
        "validation", level="L1", n_weeks=1, n_episodes=10_000
    )
    env = make_train_env("L1")
    thetas = np.round(np.arange(1.0, 3.0 + 1e-9, 0.05), 4)
    sweep = sweep_thresholds(env, eval_set, thetas)
    sweep.to_csv(ROOT / "threshold_sweep.csv", index=False)
    best = sweep.loc[sweep["mean_profit_ratio"].idxmax()]
    payload = {
        "split": "validation",
        "level": "L1",
        "n_episodes": eval_set.n_episodes,
        "scenario_seed": int(eval_set.seed),
        "theta_start": 1.0,
        "theta_stop": 3.0,
        "theta_step": 0.05,
        "objective": "mean_profit_ratio (profit per turnip / base)",
        "best_theta": float(best["theta"]),
        "best_mean_profit_ratio": float(best["mean_profit_ratio"]),
        "best_mean_profit_bells": float(best["mean_profit_bells"]),
        "best_losing_share": float(best["losing_share"]),
    }
    (ROOT / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(sweep["theta"], sweep["mean_profit_ratio"], color="#4c72b0")
    ax.axvline(payload["best_theta"], color="#c44e52", linestyle="--", label="best theta")
    ax.set_xlabel("theta")
    ax.set_ylabel("mean profit ratio")
    ax.set_title("Threshold-rule validation sweep (L1, 10,000 weeks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "threshold_sweep.png", dpi=150)
    fig.savefig(ROOT / "threshold_sweep.pdf")
    plt.close(fig)
    print(
        f"best theta={payload['best_theta']:.2f} "
        f"mean_profit_ratio={payload['best_mean_profit_ratio']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
