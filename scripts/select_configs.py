"""Choose each study's configuration by full-budget training on several seeds.

Tuning scores one seed, and for Recurrent PPO a much shorter run. Here the best
few trials of every study are trained with the final budget and protocol on
seeds that are not used for the final runs, and scored on validation episodes.
The configuration with the highest mean is written to ``selected_config.json``.
The test split is never used. Finished runs are skipped.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import optuna

from turnip.train import train_run, write_json
from turnip.tune import PRIMARY_KEYS, open_study

REPO = Path(__file__).resolve().parents[1]
TUNING = REPO / "results" / "tuning"
ROOT = REPO / "results" / "selection"
LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
SEEDS = (47, 48, 49)
TOP_K = 3
VALIDATION_EPISODES = {"L0": 2000, "L1": 2000, "L2_4": 500, "L2_12": 500}


def candidates(level: str, algorithm: str) -> list[tuple[int, float, dict]]:
    """The ``TOP_K`` best distinct configurations as ``(trial, value, effective)``."""
    study = open_study(TUNING / level / algorithm, algorithm, level)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    chosen: list[tuple[int, float, dict]] = []
    for trial in sorted(done, key=lambda t: t.value, reverse=True):
        effective = trial.user_attrs["effective_hyperparams"]
        if all(effective != other for _, _, other in chosen):
            chosen.append((trial.number, float(trial.value), effective))
        if len(chosen) == TOP_K:
            break
    return chosen


def _run(job: dict) -> str:
    output = Path(job["output"])
    if not (output / "summary.json").exists():
        train_run(
            algorithm=job["algorithm"],
            level_key=job["level"],
            seed=job["seed"],
            hyperparams=job["hyperparams"],
            curve_every=0,
            curve_episodes=VALIDATION_EPISODES[job["level"]],
            output_dir=output,
            save=False,
        )
    return str(output.relative_to(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    found = {(lv, a): candidates(lv, a) for lv in LEVELS for a in ALGORITHMS}
    jobs = [
        {
            "level": level,
            "algorithm": algorithm,
            "seed": seed,
            "hyperparams": effective,
            "output": str(ROOT / level / algorithm / f"trial{number}" / f"seed{seed}"),
        }
        for (level, algorithm), rows in found.items()
        for number, _, effective in rows
        for seed in SEEDS
    ]
    jobs.sort(key=lambda job: job["algorithm"] != "ppo_recurrent")
    print(f"RUNNING {len(jobs)} selection runs", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, job): job["output"] for job in jobs}
        for future in as_completed(futures):
            try:
                print("OK", future.result(), flush=True)
            except Exception as error:
                failures.append(futures[future])
                print("FAILED", futures[future], repr(error), flush=True)
    if failures:
        return 1
    for (level, algorithm), rows in found.items():
        table = []
        for number, value, effective in rows:
            base = ROOT / level / algorithm / f"trial{number}"
            scores = [
                json.loads((base / f"seed{s}" / "summary.json").read_text())[
                    "final_validation"
                ][PRIMARY_KEYS[level]]
                for s in SEEDS
            ]
            table.append(
                {
                    "trial": number,
                    "tuning_value": value,
                    "seed_scores": scores,
                    "mean_score": sum(scores) / len(scores),
                    "effective": effective,
                }
            )
        winner = max(table, key=lambda row: row["mean_score"])
        write_json(
            TUNING / level / algorithm / "selected_config.json",
            {"effective": winner["effective"], "trial_number": winner["trial"],
             "seeds": list(SEEDS), "candidates": table},
        )
        print("SELECTED", level, algorithm, winner["trial"], round(winner["mean_score"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
