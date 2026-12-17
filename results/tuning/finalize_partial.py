"""Finalize time-limited Optuna studies from their SQLite files.

The planned searches were 50 trials per algorithm and level. The compute budget
stopped them before that; this script records the completed trials, marks any
interrupted trial as failed, writes the best effective configuration, and saves
the same tables/plots as a fully completed study. It never trains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from turnip.tune import (
    HYPERPARAM_CLASSES,
    PRIMARY_KEYS,
    _plot_history,
    _plot_importance,
    effective_hyperparams,
)

REPO = Path(__file__).resolve().parents[2]
TUNING = REPO / "results" / "tuning"
PLANNED = 50


def _study_path(level: str, algorithm: str) -> Path:
    return TUNING / level / algorithm / "study.db"


def _finalize(level: str, algorithm: str) -> dict[str, Any]:
    path = _study_path(level, algorithm)
    if not path.exists():
        raise FileNotFoundError(path)
    output = path.parent
    study = optuna.load_study(
        study_name=f"{algorithm}_{level}", storage=f"sqlite:///{path}"
    )
    # Any process killed mid-trial leaves a RUNNING trial. Close those first.
    for trial in study.get_trials(
        deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)
    ):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    complete = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not complete:
        raise RuntimeError(f"no completed trials in {path}")
    best = study.best_trial
    effective = best.user_attrs.get("effective_hyperparams")
    if not isinstance(effective, dict):
        effective = effective_hyperparams(algorithm, best.params)
    payload = {
        "algorithm": algorithm,
        "level": level,
        "trial_number": best.number,
        "value": best.value,
        "primary_key": PRIMARY_KEYS[level],
        "n_validation_episodes": 500 if level in {"L0", "L1"} else 100,
        "n_trials": PLANNED,
        "trial_steps": (
            20_000
            if algorithm == "ppo_recurrent" and level in {"L0", "L1"}
            else 50_000
            if algorithm == "ppo_recurrent"
            else 100_000
        ),
        "training_seed": 42,
        "n_trials_planned": PLANNED,
        "n_trials_total": len(study.trials),
        "n_trials_completed": len(complete),
        "time_limited": len(complete) < PLANNED,
        "best_params": best.params,
        "effective": effective,
        "protocol": best.user_attrs.get("protocol"),
        "obs_mode": best.user_attrs.get("obs_mode"),
        "warmstart": True,
    }
    (output / "best_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    frame = study.trials_dataframe()
    frame.to_csv(output / "trials.csv", index=False)
    records = []
    for trial in study.trials:
        records.append(
            {
                "number": trial.number,
                "state": str(trial.state),
                "value": trial.value,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
                "seconds": (
                    None
                    if trial.datetime_start is None or trial.datetime_complete is None
                    else (trial.datetime_complete - trial.datetime_start).total_seconds()
                ),
            }
        )
    (output / "study.json").write_text(
        json.dumps(records, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception:  # noqa: BLE001 - optional diagnostic
        importance = {}
    pd.DataFrame(
        sorted(importance.items(), key=lambda item: item[1], reverse=True),
        columns=["parameter", "importance"],
    ).to_csv(output / "parameter_importance.csv", index=False)
    _plot_importance(importance, output / "parameter_importance.png")
    _plot_history(study, output / "optimization_history.png")
    print(
        f"FINALIZED {algorithm} {level}: completed={len(complete)}/{PLANNED} "
        f"best_trial={best.number} value={best.value:.2f}",
        flush=True,
    )
    return payload


def main() -> int:
    count = 0
    for db_path in sorted(TUNING.glob("*/*/study.db")):
        algorithm = db_path.parent.name
        level = db_path.parent.parent.name
        if algorithm not in HYPERPARAM_CLASSES:
            continue
        if (db_path.parent / "best_config.json").exists():
            print(f"SKIP {algorithm} {level} (best_config exists)")
            continue
        _finalize(level, algorithm)
        count += 1
    print(f"finalized {count} studies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
