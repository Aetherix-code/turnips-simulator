"""Optuna (TPE) hyperparameter search for one algorithm and one level.

Each trial trains a policy with the same seed, evaluates it on a fixed slice
of the validation split, and returns the level's primary validation metric.
The test split is never touched. All trial records, the best effective
configuration, and the parameter-importance plot are saved under the output
directory.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import torch
import yaml

from turnip.agents.hyperparams import (
    DQNHyperparams,
    PPOHyperparams,
    RecurrentPPOHyperparams,
)
from turnip.evaluate import LEVELS, level_shape
from turnip.train import train_run

HYPERPARAM_CLASSES = {
    "dqn": DQNHyperparams,
    "ppo": PPOHyperparams,
    "ppo_recurrent": RecurrentPPOHyperparams,
}
PRIMARY_KEYS = {
    "L0": "mean_weekly_trading_profit",
    "L1": "mean_weekly_trading_profit",
    "L2_4": "mean_terminal_wealth",
    "L2_12": "mean_terminal_wealth",
}


def load_search_space(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    space = data.get("search_space")
    if not isinstance(space, Mapping):
        raise ValueError(f"{path} has no search_space mapping")
    return dict(space)


def _categorical(trial, name: str, choices: Sequence[Any]) -> Any:
    """Suggest a categorical value; list/tuple choices are stored as labels."""
    if any(isinstance(choice, (list, tuple)) for choice in choices):
        labels = [json.dumps(list(choice)) for choice in choices]
        chosen = trial.suggest_categorical(name, labels)
        return json.loads(chosen)
    return trial.suggest_categorical(name, list(choices))


def sample_params(
    trial: optuna.Trial,
    algorithm: str,
    level_key: str,
    search_space: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Sample one valid tuple from the YAML search space."""
    _env_level, weeks = level_shape(level_key)
    min_steps = 13 * weeks
    params: dict[str, Any] = {}
    names = list(search_space)
    if algorithm in {"ppo", "ppo_recurrent"}:
        # n_steps must cover one whole episode (spec 5.5), and n_steps must be
        # divisible by batch_size (PPOHyperparams.validate). Sample from the
        # valid joint pairs rather than two independent distributions: Optuna's
        # relational storage does not allow a categorical space to change
        # between trials.
        n_steps_spec = search_space["n_steps"]
        allowed = [value for value in n_steps_spec["choices"] if int(value) >= min_steps]
        if not allowed:
            raise ValueError(
                f"no n_steps choice covers {weeks} weeks (need >= {min_steps})"
            )
        batch_choices = [int(value) for value in search_space["batch_size"]["choices"]]
        pairs = [
            (int(n_steps), int(batch_size))
            for n_steps in allowed
            for batch_size in batch_choices
            if int(n_steps) % int(batch_size) == 0
        ]
        if not pairs:
            raise ValueError("no valid (n_steps, batch_size) pair in the search space")
        label = trial.suggest_categorical(
            "n_steps_batch", [f"{n_steps}x{batch_size}" for n_steps, batch_size in pairs]
        )
        n_steps, batch_size = (int(part) for part in label.split("x"))
        params["n_steps"] = n_steps
        params["batch_size"] = batch_size
        trial.set_user_attr("n_steps", n_steps)
        trial.set_user_attr("batch_size", batch_size)
        names = [name for name in names if name not in {"n_steps", "batch_size"}]
    for name in names:
        spec = search_space[name]
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        elif kind == "categorical":
            params[name] = _categorical(trial, name, spec["choices"])
        else:
            raise ValueError(f"unknown search-space type {kind!r} for {name}")
    return params


def effective_hyperparams(algorithm: str, params: Mapping[str, Any]) -> dict[str, Any]:
    factory = HYPERPARAM_CLASSES[algorithm]
    return factory.from_mapping(params).to_dict()


def _warmstart_effective(algorithm: str, level_key: str) -> dict[str, Any] | None:
    """The frozen manual-search configuration, used as one prior trial.

    The earlier pilot selected a configuration on seed 42. Enqueuing
    it gives the TPE search a strong anchor while still allowing 49 further
    trials. The L1 configuration is reused for L0, and the L2 four-week
    configuration is reused for L2 twelve-week after raising ``n_steps`` to
    cover one whole episode.
    """
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "warmstart.json"
    )
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    source_level = "L1" if level_key in {"L0", "L1"} else "L2"
    try:
        effective = dict(payload["candidates"][source_level][algorithm]["hyperparams"])
    except KeyError:
        return None
    if float(effective.get("ent_coef", 1.0)) <= 0.0:
        effective["ent_coef"] = 1e-8
    _env_level, weeks = level_shape(level_key)
    minimum_steps = 13 * weeks
    if algorithm in {"ppo", "ppo_recurrent"} and int(effective["n_steps"]) < minimum_steps:
        effective["n_steps"] = 256
        effective["batch_size"] = 64
    return effective


def _trial_params_from_effective(
    algorithm: str,
    effective: Mapping[str, Any],
    search_space: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    names = set(search_space)
    result: dict[str, Any] = {}
    if algorithm in {"ppo", "ppo_recurrent"}:
        result["n_steps_batch"] = (
            f"{int(effective['n_steps'])}x{int(effective['batch_size'])}"
        )
        names -= {"n_steps", "batch_size"}
    for name in names:
        value = effective[name]
        if isinstance(value, (list, tuple)):
            result[name] = json.dumps(list(value))
        else:
            result[name] = value
    return result


def default_trial_steps(algorithm: str, level_key: str) -> int:
    if algorithm == "ppo_recurrent":
        return 20_000 if level_key in {"L0", "L1"} else 50_000
    return 100_000


def search_space_for(algorithm: str, path: Path | None = None) -> dict[str, Any]:
    name = "ppo_rec" if algorithm == "ppo_recurrent" else algorithm
    default = Path(__file__).resolve().parents[1] / "configs" / "optuna" / f"{name}.yaml"
    return load_search_space(default if path is None else Path(path))


def open_study(
    output: Path,
    algorithm: str,
    level_key: str,
    *,
    sampler_seed: int = 42,
    search_space: Mapping[str, Any] | None = None,
    warmstart: bool = True,
) -> optuna.Study:
    """Create the study under ``output``, or reopen it to add more trials."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=f"{algorithm}_{level_key}",
        storage=optuna.storages.RDBStorage(
            f"sqlite:///{output / 'study.db'}", engine_kwargs={"connect_args": {"timeout": 60}}
        ),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=sampler_seed, constant_liar=True),
        load_if_exists=True,
    )
    if warmstart and not study.trials:
        effective = _warmstart_effective(algorithm, level_key)
        if effective is not None:
            space = search_space_for(algorithm) if search_space is None else search_space
            study.enqueue_trial(_trial_params_from_effective(algorithm, effective, space))
    return study


def make_objective(
    algorithm: str,
    level_key: str,
    *,
    search_space: Mapping[str, Any],
    trial_steps: int,
    n_validation: int,
    training_seed: int = 42,
    protocol: str | None = None,
):
    """The Optuna objective: train one configuration and score it on validation."""

    def objective(trial: optuna.Trial) -> float:
        params = sample_params(trial, algorithm, level_key, search_space)
        effective = effective_hyperparams(algorithm, params)
        started = time.perf_counter()
        result = train_run(
            algorithm=algorithm,
            level_key=level_key,
            seed=training_seed,
            hyperparams=effective,
            steps=trial_steps,
            protocol=protocol,
            curve_every=0,
            curve_episodes=n_validation,
            output_dir=None,
            save=False,
        )
        value = float(result["final_validation"][PRIMARY_KEYS[level_key]])
        trial.set_user_attr("effective_hyperparams", effective)
        trial.set_user_attr("obs_mode", result["obs_mode"])
        trial.set_user_attr("protocol", result["protocol"])
        trial.set_user_attr("trial_steps", trial_steps)
        trial.set_user_attr("n_validation_episodes", n_validation)
        trial.set_user_attr("actual_steps", result["actual_steps"])
        trial.set_user_attr("runtime_seconds", time.perf_counter() - started)
        print(
            f"TRIAL {algorithm} {level_key} {trial.number} value={value:.2f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )
        return value

    return objective


def write_study_artifacts(
    study: optuna.Study,
    output: Path,
    algorithm: str,
    level_key: str,
    *,
    n_planned: int,
    trial_steps: int,
    n_validation: int,
    training_seed: int = 42,
) -> dict[str, Any]:
    """Write the trial table, best configuration, and plots of a study."""
    output = Path(output)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError(f"no complete trials in {output}")

    study.trials_dataframe().to_csv(output / "trials.csv", index=False)
    records = [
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
        for trial in study.trials
    ]
    with (output / "study.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(records, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")

    best = study.best_trial
    best_effective = best.user_attrs.get("effective_hyperparams")
    if best_effective is None:
        best_effective = effective_hyperparams(algorithm, best.params)
    payload = {
        "algorithm": algorithm,
        "level": level_key,
        "trial_number": best.number,
        "value": best.value,
        "primary_key": PRIMARY_KEYS[level_key],
        "n_validation_episodes": n_validation,
        "n_trials": n_planned,
        "n_trials_planned": n_planned,
        "n_trials_completed": len(complete),
        "time_limited": len(complete) < n_planned,
        "trial_steps": trial_steps,
        "training_seed": training_seed,
        "best_params": best.params,
        "effective": best_effective,
        "protocol": best.user_attrs.get("protocol"),
        "obs_mode": best.user_attrs.get("obs_mode"),
    }
    with (output / "best_config.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")

    # Parameter importance. It is undefined for a single trial or all-equal values.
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
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optuna tuning for one algorithm and level.")
    parser.add_argument("--algorithm", required=True, choices=sorted(HYPERPARAM_CLASSES))
    parser.add_argument("--level", required=True, choices=tuple(LEVELS))
    parser.add_argument("--n-trials", type=int, default=50, help="total completed trials wanted")
    parser.add_argument("--trial-steps", type=int, default=None)
    parser.add_argument("--n-validation", type=int, default=500)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protocol", choices=("direct", "curriculum"), default=None)
    parser.add_argument("--search-space", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-warmstart", action="store_true")
    args = parser.parse_args(argv)

    if args.n_trials < 1:
        raise ValueError("--n-trials must be positive")
    torch.set_num_threads(1)
    space = search_space_for(args.algorithm, args.search_space)
    steps = args.trial_steps or default_trial_steps(args.algorithm, args.level)
    study = open_study(
        args.output_dir,
        args.algorithm,
        args.level,
        sampler_seed=args.seed,
        search_space=space,
        warmstart=not args.no_warmstart,
    )
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    objective = make_objective(
        args.algorithm,
        args.level,
        search_space=space,
        trial_steps=steps,
        n_validation=args.n_validation,
        training_seed=args.training_seed,
        protocol=args.protocol,
    )
    study.optimize(objective, n_trials=max(args.n_trials - done, 0), catch=(Exception,))
    best = write_study_artifacts(
        study,
        args.output_dir,
        args.algorithm,
        args.level,
        n_planned=args.n_trials,
        trial_steps=steps,
        n_validation=args.n_validation,
        training_seed=args.training_seed,
    )
    print(f"BEST {args.algorithm} {args.level} trial={best['trial_number']} value={best['value']:.2f}")
    return 0


def _plot_importance(importance: Mapping[str, float], path: Path) -> None:
    items = sorted(importance.items(), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.35 * len(items) + 1)))
    if items:
        ax.barh([name for name, _ in items], [value for _, value in items], color="#4c72b0")
        ax.set_xlabel("Importance")
    else:
        ax.text(0.5, 0.5, "Importance unavailable", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title("Optuna parameter importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_history(study: optuna.Study, path: Path) -> None:
    numbers: list[int] = []
    values: list[float] = []
    best: list[float] = []
    running_best = -math.inf
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
            continue
        numbers.append(int(trial.number))
        values.append(float(trial.value))
        running_best = max(running_best, float(trial.value))
        best.append(running_best)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(numbers, values, marker="o", markersize=3, label="trial value")
    ax.step(numbers, best, where="post", color="#c44e52", label="best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation objective")
    ax.set_title("Optuna optimization history")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
