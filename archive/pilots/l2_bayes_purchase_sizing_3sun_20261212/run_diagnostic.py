"""Time L2 purchase sizing on three Sunday states from one validation episode.

Uses 16 outer weeks and 32 inner forecast trajectories. Live selling between
those Sundays uses the same 32-trajectory forecast. This is not a validation
study, and it does not train, load an RL model, or read the test split.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

from turnip.bayes import BayesianPolicy
from turnip.config import env_config_for
from turnip.eval_sets import build_split_set
from turnip.price_generator import PATTERN_NAMES

OUT = Path(__file__).resolve().parent
N_OUTER = 16
N_INNER = 32
N_SUNDAYS = 3


def main() -> None:
    started = time.perf_counter()
    targets = ("sundays.json", "metadata.json")
    existing = [name for name in targets if (OUT / name).exists()]
    if existing:
        raise RuntimeError(f"refusing to overwrite {existing}")

    eval_set = build_split_set("validation", level="L2", n_weeks=4, n_episodes=1)
    if eval_set.seed != 200_004 or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    env = env_config_for("L2_4").to_env()
    policy = BayesianPolicy(
        kappa=0.9,
        n_trajectories=N_INNER,
        seed=0,
        purchase_sizing=True,
        n_purchase_trajectories=N_OUTER,
        n_purchase_inner=N_INNER,
        purchase_seed=0,
    )
    weeks = next(iter(eval_set.episodes()))
    obs, info = env.reset(options={"weeks": weeks})
    policy.reset(info)
    rows = []
    terminated = truncated = False
    while not (terminated or truncated) and len(rows) < N_SUNDAYS:
        phase = int(info["state"]["phase"])
        if phase == 0:
            cash = int(info["state"]["bells"])
            base = int(info["state"]["base"])
            week_index = int(info["state"]["week_index"])
            clock = time.perf_counter()
            action = int(policy.act(obs, info))
            elapsed = time.perf_counter() - clock
            decision = policy.last_purchase
            if decision is None or policy._filter is None:
                raise RuntimeError("Sunday did not produce a purchase decision")
            prior = [float(value) for value in policy._filter.pattern_posterior()]
            rows.append(
                {
                    "episode": 0,
                    "week_index": week_index,
                    "available_cash": cash,
                    "base_price": base,
                    "pattern_names": list(PATTERN_NAMES),
                    "pattern_prior": prior,
                    "expected_profit": [
                        float(item.expected_profit) for item in decision.evaluations
                    ],
                    "quantity": [int(item.quantity) for item in decision.evaluations],
                    "selected_action": int(decision.action),
                    "seconds": elapsed,
                }
            )
            if action != decision.action:
                raise RuntimeError("the policy returned a different action from the decision")
        else:
            action = int(policy.act(obs, info))
        obs, _reward, terminated, truncated, info = env.step(action)

    if len(rows) != N_SUNDAYS:
        raise RuntimeError(f"recorded {len(rows)} Sundays")
    (OUT / "sundays.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    metadata = {
        "dataset": eval_set.name,
        "split": "validation",
        "scenario_seed": int(eval_set.seed),
        "episode": 0,
        "n_sundays": N_SUNDAYS,
        "n_outer": N_OUTER,
        "n_inner": N_INNER,
        "live_forecast_trajectories": N_INNER,
        "kappa": 0.9,
        "purchase_seed": 0,
        "prediction_seed": 0,
        "objective": "expected_trading_profit",
        "horizon": "one_week",
        "purchase_sizing": True,
        "total_runtime_seconds": time.perf_counter() - started,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "gymnasium": version("gymnasium"),
        },
        "rl_models_loaded": False,
        "test_split_accessed": False,
        "full_validation": False,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for row in rows:
        profits = ", ".join(f"{value:.1f}" for value in row["expected_profit"])
        print(
            f"week {row['week_index']} cash={row['available_cash']} base={row['base_price']} "
            f"action={row['selected_action']} seconds={row['seconds']:.3f} "
            f"profit=[{profits}]",
            flush=True,
        )
        print(f"  prior={row['pattern_prior']}", flush=True)
    print(f"total_seconds={metadata['total_runtime_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
