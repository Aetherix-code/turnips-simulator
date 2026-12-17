"""Bring all 12 Optuna studies to the planned number of completed trials.

One worker process runs one trial at a time, so long studies are spread over all
cores. Existing studies are resumed. Run again after an interruption.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import optuna
import torch

from turnip.tune import (
    default_trial_steps,
    make_objective,
    open_study,
    search_space_for,
    write_study_artifacts,
)

REPO = Path(__file__).resolve().parents[1]
TUNING = REPO / "results" / "tuning"
LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
N_VALIDATION = 500


def _counts(level: str, algorithm: str) -> tuple[int, int]:
    """``(completed, failed)`` trials of one study."""
    states = [t.state for t in open_study(TUNING / level / algorithm, algorithm, level).trials]
    return (
        states.count(optuna.trial.TrialState.COMPLETE),
        states.count(optuna.trial.TrialState.FAIL),
    )


def _one_trial(level: str, algorithm: str, sampler_seed: int) -> None:
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = open_study(TUNING / level / algorithm, algorithm, level, sampler_seed=sampler_seed)
    objective = make_objective(
        algorithm,
        level,
        search_space=search_space_for(algorithm),
        trial_steps=default_trial_steps(algorithm, level),
        n_validation=N_VALIDATION,
    )
    study.optimize(objective, n_trials=1, catch=(Exception,))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--n-trials", type=int, default=50)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    keys = [(level, algorithm) for level in LEVELS for algorithm in ALGORITHMS]
    completed, failed_before, queued = {}, {}, {key: 0 for key in keys}
    for key in keys:
        completed[key], failed_before[key] = _counts(*key)
    remaining = {key: max(args.n_trials - completed[key], 0) for key in keys}
    print("REMAINING", {f"{a}_{level}": n for (level, a), n in remaining.items()}, flush=True)
    serial = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        running: dict = {}
        while True:
            while len(running) < args.workers:
                open_keys = [k for k in keys if queued[k] < remaining[k]]
                if not open_keys:
                    break
                # The study furthest from done goes first.
                key = max(open_keys, key=lambda k: (remaining[k] - queued[k]) / remaining[k])
                queued[key] += 1
                serial += 1
                running[pool.submit(_one_trial, *key, 1000 + serial)] = key
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                key = running.pop(future)
                future.result()
    for level, algorithm in keys:
        complete, failed = _counts(level, algorithm)
        study = open_study(TUNING / level / algorithm, algorithm, level)
        write_study_artifacts(
            study,
            TUNING / level / algorithm,
            algorithm,
            level,
            n_planned=args.n_trials,
            trial_steps=default_trial_steps(algorithm, level),
            n_validation=N_VALIDATION,
        )
        print(f"STUDY {algorithm} {level} completed={complete} failed={failed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
