"""Train the five-seed final policies and the L1 ablations.

Training parameters come from the saved Optuna best configurations under
``results/tuning/<level>/<algorithm>/best_config.json``. Models and curves are
written under ``results/train/``. Completed runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from turnip.train import train_run

REPO = Path(__file__).resolve().parents[1]
TUNING = REPO / "results" / "tuning"
TRAIN = REPO / "results" / "train"
LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
SEEDS = (42, 43, 44, 45, 46)
STEPS = {"L0": 100_000, "L1": 200_000, "L2_4": 200_000, "L2_12": 200_000}
CURVE_EPISODES = {"L0": 500, "L1": 500, "L2_4": 100, "L2_12": 100}
CURVE_EVERY = 20_000


def _best_config(level: str, algorithm: str) -> dict[str, Any]:
    path = TUNING / level / algorithm / "selected_config.json"
    if not path.exists():  # written by select_configs.py
        path = TUNING / level / algorithm / "best_config.json"
    if not path.exists():
        raise FileNotFoundError(f"missing tuning result {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _main_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for level in LEVELS:
        for algorithm in ALGORITHMS:
            best = _best_config(level, algorithm)
            for seed in SEEDS:
                jobs.append(
                    {
                        "kind": "final",
                        "label": f"{level}_{algorithm}_seed{seed}",
                        "level": level,
                        "algorithm": algorithm,
                        "seed": seed,
                        "hyperparams": best["effective"],
                        "output_dir": TRAIN / "final" / level / algorithm / f"seed{seed}",
                        "steps": STEPS[level],
                        "curve_every": CURVE_EVERY,
                        "curve_episodes": CURVE_EPISODES[level],
                        "obs_mode": None,
                        "protocol": None,
                        "belief_settings": None,
                    }
                )
    return jobs


def _ablation_jobs() -> list[dict[str, Any]]:
    ppo = _best_config("L1", "ppo")["effective"]
    dqn = _best_config("L1", "dqn")["effective"]
    definitions = [
        ("ppo_hist", "ppo", "hist", ppo, None),
        ("dqn_min", "dqn", "min", dqn, None),
        ("ppo_belief", "ppo", "belief", ppo, {"n_trajectories": 32, "seed": 0}),
        ("dqn_belief", "dqn", "belief", dqn, {"n_trajectories": 32, "seed": 0}),
    ]
    jobs: list[dict[str, Any]] = []
    for label, algorithm, obs_mode, hyperparams, belief_settings in definitions:
        for seed in (42, 43, 44):
            jobs.append(
                {
                    "kind": "ablation",
                    "label": f"{label}_seed{seed}",
                    "level": "L1",
                    "algorithm": algorithm,
                    "seed": seed,
                    "hyperparams": hyperparams,
                    "output_dir": TRAIN / "ablations" / label / f"seed{seed}",
                    "steps": STEPS["L1"],
                    "curve_every": 0,
                    "curve_episodes": 100,
                    "obs_mode": obs_mode,
                    "protocol": "curriculum",
                    "belief_settings": belief_settings,
                }
            )
    return jobs


def _run(job: dict[str, Any]) -> dict[str, Any]:
    output = Path(job["output_dir"])
    if (output / "model.zip").exists() and (output / "summary.json").exists():
        return {"label": job["label"], "skipped": True, "output": str(output)}
    started = time.perf_counter()
    result = train_run(
        algorithm=job["algorithm"],
        level_key=job["level"],
        seed=job["seed"],
        hyperparams=job["hyperparams"],
        steps=job["steps"],
        obs_mode=job["obs_mode"],
        protocol=job["protocol"],
        belief_settings=job["belief_settings"],
        curve_every=job["curve_every"],
        curve_episodes=job["curve_episodes"],
        output_dir=output,
    )
    return {
        "label": job["label"],
        "skipped": False,
        "output": str(output),
        "seconds": time.perf_counter() - started,
        "actual_steps": result["actual_steps"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("main", "ablations", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = []
    if args.phase in {"main", "all"}:
        jobs.extend(_main_jobs())
    if args.phase in {"ablations", "all"}:
        jobs.extend(_ablation_jobs())
    # Put the longer runs first so the pool is not left with one slow tail.
    jobs.sort(key=lambda job: (job["algorithm"] != "ppo_recurrent", job["level"] != "L2_12"))
    print(f"RUNNING {len(jobs)} training jobs with {args.workers} workers", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                print("OK", json.dumps(result, sort_keys=True), flush=True)
            except Exception as exc:  # noqa: BLE001 - report all failures at the end
                failures.append((job["label"], repr(exc)))
                print("FAIL", job["label"], repr(exc), flush=True)
    if failures:
        print("FAILURES", failures, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
