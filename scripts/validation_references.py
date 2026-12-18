"""Evaluate the reference policies on the validation slices used by curves.

The learning-efficiency table compares validation curves with the Bayesian
baseline on the same validation episodes, so those reference values are
saved separately here.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from turnip.evaluate import (
    LEVELS,
    bayesian_kappa,
    build_eval_set,
    evaluate_reference,
    score_frame,
    write_policy_result,
)

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "final"
VAL_N = {"L0": 500, "L1": 500, "L2_4": 100, "L2_12": 100}


def _theta() -> float:
    path = REPO / "results" / "threshold_sweep" / "summary.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["best_theta"])
    return 2.0


def _tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # L0 and L1 use the same one-week validation weeks, so L1 results are
    # copied to L0 after this script runs.
    for level in ("L1", "L2_4", "L2_12"):
        prefix = {"L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}[level]
        names = ["random", "hindsight", f"threshold_{_theta():.2f}"]
        names += [f"fixed_slot_{slot:02d}" for slot in range(12)]
        if level == "L1":
            names += ["bayesian_b1", "bayesian_known"]
        else:
            names += ["bayesian_a", "bayesian_b"]
        for reference in names:
            tasks.append(
                {
                    "name": f"{prefix}_{reference}",
                    "level": level,
                    "reference": reference,
                }
            )
    return tasks


def _run(task: dict[str, Any]) -> dict[str, Any]:
    level = task["level"]
    eval_set = build_eval_set(level, "validation", n_episodes=VAL_N[level])
    started = time.perf_counter()
    # The known-pattern reference belongs to L0; L0 and L1 share these weeks.
    reference_level = "L0" if task["reference"] == "bayesian_known" else level
    frame, _display, stats = evaluate_reference(
        task["reference"], reference_level, eval_set, policy_name=task["name"]
    )
    episodes, summary = score_frame(frame, level)
    extra = {
        "dataset": eval_set.name,
        "scenario_seed": int(eval_set.seed),
        "kind": "validation_reference",
        "reference": task["reference"],
        "privileged": task["reference"] == "hindsight",
        "deployable": task["reference"] != "hindsight",
        "seconds": time.perf_counter() - started,
    }
    if stats is not None:
        extra["bayesian_stats"] = {
            "prediction_calls": int(stats.prediction_calls),
            "prior_propagations": int(stats.prior_propagations),
            "stationary_recoveries": int(stats.stationary_recoveries),
            "zero_posterior_events": int(stats.zero_posterior_events),
        }
    if task["reference"].startswith("bayesian"):
        extra["kappa"] = bayesian_kappa(reference_level)
    write_policy_result(
        ROOT / "validation_policies" / level / task["name"],
        policy_name=task["name"],
        level_key=level,
        frame=frame,
        episodes=episodes,
        summary=summary,
        extra=extra,
    )
    return {"name": task["name"], "level": level, "summary": summary}


def main() -> int:
    tasks = _tasks()
    results: dict[str, dict[str, Any]] = {level: {} for level in LEVELS}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_run, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            result = future.result()
            results[task["level"]][task["name"]] = result["summary"]
            print("SAVED", task["name"], flush=True)
    results["L0"] = {k: v for k, v in results["L1"].items() if not k.endswith("bayesian_b1")}
    results["L1"].pop("l1_bayesian_known", None)
    for level in LEVELS:
        entries = results[level]
        fixed = {
            name: summary
            for name, summary in entries.items()
            if "_fixed_slot_" in name
        }
        if fixed:
            key = "mean_terminal_wealth" if level.startswith("L2") else "mean_weekly_trading_profit"
            best_name = max(fixed, key=lambda name: fixed[name][key])
            results[level]["best_fixed_slot"] = {
                "name": best_name,
                "mean_primary": fixed[best_name][key],
            }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "validation_references.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
