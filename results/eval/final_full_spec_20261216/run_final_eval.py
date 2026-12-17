"""Evaluate every frozen policy on the full held-out test sets.

The policy list includes the five seeds of every algorithm and level, the four
L1 ablations, and the random, fixed-slot, threshold, Bayesian, and privileged
hindsight references. Bayesian references are split into episode chunks so the
expensive filter runs on several CPU cores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turnip.eval_sets import EvalSet
from turnip.evaluate import (
    LEVELS,
    bayesian_kappa,
    build_eval_set,
    evaluate_model,
    evaluate_reference,
    make_env,
    score_frame,
    write_policy_result,
)
from turnip.train import load_model

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parent
TRAIN = REPO / "results" / "train"
TUNING = REPO / "results" / "tuning"
SEEDS = (42, 43, 44, 45, 46)
TEST_EPISODES = {"L0": 10_000, "L1": 10_000, "L2_4": 2_000, "L2_12": 2_000}
BAYESIAN_CHUNKS = 8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _train_config(path: Path) -> dict[str, Any]:
    return json.loads((path / "config.json").read_text(encoding="utf-8"))


def _level_prefix(level: str) -> str:
    return {"L0": "l0", "L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}[level]


def _specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    # Main five-seed RL policies.
    for level in LEVELS:
        for algorithm in ("dqn", "ppo", "ppo_recurrent"):
            for seed in SEEDS:
                run_dir = TRAIN / "final" / level / algorithm / f"seed{seed}"
                model_path = run_dir / "model.zip"
                if not model_path.exists():
                    raise FileNotFoundError(model_path)
                config = _train_config(run_dir)
                specs.append(
                    {
                        "name": f"{_level_prefix(level)}_{algorithm}_seed{seed}",
                        "kind": "rl",
                        "level": level,
                        "algorithm": algorithm,
                        "seed": seed,
                        "model_path": str(model_path),
                        "config_path": str(run_dir / "config.json"),
                        "obs_mode": config["obs_mode"],
                        "protocol": config["protocol"],
                        "hyperparams": config["hyperparams"],
                        "belief_settings": config.get("belief_settings"),
                        "label": "main",
                        "reference": None,
                    }
                )
    # L1 ablations (three seeds each). The two belief-observation ablations
    # were trained and saved, but their full-test evaluation was excluded
    # because the belief provider made ten thousand episodes prohibitively
    # slow and the saved first pass had a saturated expected-maximum feature.
    for label, algorithm in (
        ("ppo_hist", "ppo"),
        ("dqn_min", "dqn"),
    ):
        for seed in (42, 43, 44):
            run_dir = TRAIN / "ablations" / label / f"seed{seed}"
            model_path = run_dir / "model.zip"
            if not model_path.exists():
                raise FileNotFoundError(model_path)
            config = _train_config(run_dir)
            specs.append(
                {
                    "name": f"l1_abl_{label}_seed{seed}",
                    "kind": "rl",
                    "level": "L1",
                    "algorithm": algorithm,
                    "seed": seed,
                    "model_path": str(model_path),
                    "config_path": str(run_dir / "config.json"),
                    "obs_mode": config["obs_mode"],
                    "protocol": config["protocol"],
                    "hyperparams": config["hyperparams"],
                    "belief_settings": config.get("belief_settings"),
                    "label": label,
                    "reference": None,
                }
            )
    # References for every level.
    for level in LEVELS:
        prefix = _level_prefix(level)
        commons = {
            "name": "",
            "kind": "reference",
            "level": level,
            "algorithm": None,
            "seed": None,
            "model_path": None,
            "config_path": None,
            "obs_mode": None,
            "protocol": None,
            "hyperparams": None,
            "belief_settings": None,
            "label": "reference",
        }
        for reference, short in (
            ("random", "random"),
            ("hindsight", "hindsight"),
        ):
            specs.append({**commons, "name": f"{prefix}_{short}", "reference": reference})
        for slot in range(12):
            specs.append(
                {
                    **commons,
                    "name": f"{prefix}_fixed_slot_{slot:02d}",
                    "reference": f"fixed_slot_{slot:02d}",
                }
            )
        threshold_theta = _threshold_theta()
        specs.append(
            {
                **commons,
                "name": f"{prefix}_threshold_{threshold_theta:.2f}",
                "reference": f"threshold_{threshold_theta:.2f}",
            }
        )
        bayes = (
            ("bayesian_b1",)
            if level in {"L0", "L1"}
            else ("bayesian_a", "bayesian_b")
        )
        for reference in bayes:
            specs.append(
                {
                    **commons,
                    "name": f"{prefix}_{reference}",
                    "reference": reference,
                    "kappa": bayesian_kappa(level),
                }
            )
    return specs


def _threshold_theta() -> float:
    path = REPO / "results" / "eval" / "threshold_sweep_20261216" / "summary.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        return float(payload["best_theta"])
    return 2.0


def _write_specs(specs: list[dict[str, Any]]) -> None:
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_episodes": TEST_EPISODES,
        "bootstrap": {"resamples": 2000, "seed": 9001},
        "threshold_theta": _threshold_theta(),
        "specs": specs,
        "models": {
            spec["name"]: {
                "path": spec["model_path"],
                "sha256": _sha256(Path(spec["model_path"]))
                if spec.get("model_path")
                else None,
            }
            for spec in specs
            if spec.get("model_path")
        },
    }
    (ROOT / "frozen_evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (ROOT / "policy_specs.json").write_text(
        json.dumps(specs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _scenario_metadata(specs: list[dict[str, Any]]) -> None:
    payload: dict[str, Any] = {}
    for level in LEVELS:
        eval_set = build_eval_set(
            level, "test", n_episodes=TEST_EPISODES[level]
        )
        payload[level] = {
            "dataset": eval_set.name,
            "scenario_seed": int(eval_set.seed),
            "n_episodes": int(eval_set.n_episodes),
            "n_weeks": int(eval_set.n_weeks),
            "pattern_counts": [int(value) for value in eval_set.pattern_counts()],
            "pattern_sha256": hashlib.sha256(eval_set.patterns.tobytes()).hexdigest(),
            "prices_sha256": hashlib.sha256(eval_set.prices.tobytes()).hexdigest(),
            "n_policy_specs": len(specs),
        }
    (ROOT / "test_scenario_metadata.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _task(payload: dict[str, Any]) -> dict[str, Any]:
    spec = payload["spec"]
    level = spec["level"]
    start = int(payload["start"])
    stop = int(payload["stop"])
    n_episodes = TEST_EPISODES[level]
    full = build_eval_set(level, "test", n_episodes=n_episodes)
    chunk = EvalSet(
        patterns=full.patterns[start:stop],
        bases=full.bases[start:stop],
        prices=full.prices[start:stop],
        prev_patterns=full.prev_patterns[start:stop],
        seed=full.seed,
        name=f"{full.name}_chunk{start}_{stop}",
    )
    started = time.perf_counter()
    extra: dict[str, Any] = {
        "dataset": full.name,
        "scenario_seed": int(full.seed),
        "chunk_start": start,
        "chunk_stop": stop,
        "privileged": False,
        "deployable": True,
        "kind": spec["kind"],
    }
    stats_payload: dict[str, int] | None = None
    if spec["kind"] == "reference":
        frame, _display, stats = evaluate_reference(
            spec["reference"],
            level,
            chunk,
            policy_name=spec["name"],
            random_seed=int(spec.get("seed") or 0),
            random_episode_offset=start,
        )
        if stats is not None:
            stats_payload = {
                "prediction_calls": int(stats.prediction_calls),
                "prior_propagations": int(stats.prior_propagations),
                "stationary_recoveries": int(stats.stationary_recoveries),
                "zero_posterior_events": int(stats.zero_posterior_events),
            }
        extra["privileged"] = spec["reference"] == "hindsight"
        extra["deployable"] = spec["reference"] != "hindsight"
        if str(spec["reference"]).startswith("bayesian"):
            extra["kappa"] = bayesian_kappa(level)
    else:
        env = make_env(
            level,
            spec["algorithm"],
            obs_mode=spec["obs_mode"],
            seed=int(spec["seed"]),
            belief_settings=spec.get("belief_settings"),
        )
        model = load_model(
            spec["algorithm"], Path(spec["model_path"]), env
        )
        frame = evaluate_model(
            model,
            spec["algorithm"],
            level,
            chunk,
            obs_mode=spec["obs_mode"],
            policy_name=spec["name"],
            belief_settings=spec.get("belief_settings"),
            seed=int(spec["seed"]),
        )
        extra["seed"] = spec["seed"]
        extra["algorithm"] = spec["algorithm"]
        extra["obs_mode"] = spec["obs_mode"]
        extra["protocol"] = spec.get("protocol")
        extra["label"] = spec.get("label")
    frame["episode"] = frame["episode"] + start
    extra["seconds"] = time.perf_counter() - started
    return {
        "name": spec["name"],
        "frame": frame,
        "extra": extra,
        "bayesian_stats": stats_payload,
    }


def _chunk_ranges(spec: dict[str, Any]) -> list[tuple[int, int]]:
    level = spec["level"]
    n_episodes = TEST_EPISODES[level]
    chunks = 1
    if spec["kind"] == "reference" and spec.get("reference") in {
        "bayesian_b1",
        "bayesian_a",
        "bayesian_b",
    }:
        chunks = BAYESIAN_CHUNKS
    edges = np.linspace(0, n_episodes, chunks + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(chunks)]


def _is_done(spec: dict[str, Any]) -> bool:
    folder = ROOT / "policies" / spec["level"] / spec["name"]
    episodes = folder / "episodes.csv.gz"
    summary_path = folder / "summary.json"
    if not episodes.exists() or not summary_path.exists():
        return False
    if spec["kind"] == "reference" and str(spec.get("reference", "")).startswith("bayesian"):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if payload.get("kappa") is None:
            return False
        if float(payload["kappa"]) != bayesian_kappa(spec["level"]):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--compile-specs", action="store_true")
    parser.add_argument("--only-prefix", default=None)
    args = parser.parse_args()

    specs = _specs()
    if args.only_prefix is not None:
        specs = [spec for spec in specs if spec["name"].startswith(args.only_prefix)]
    _write_specs(specs)
    _scenario_metadata(specs)
    if args.compile_specs:
        print(f"{len(specs)} policy specs written")
        return 0

    pending = [
        spec
        for spec in specs
        if not _is_done(spec)
    ]
    print(f"EVALUATING {len(pending)} of {len(specs)} policy specs", flush=True)
    # Submit Bayesian chunks first so the long-running tasks start early.
    pending.sort(
        key=lambda spec: (
            not (
                spec["kind"] == "reference"
                and spec.get("reference") in {"bayesian_b1", "bayesian_a", "bayesian_b"}
            ),
            spec["level"] != "L2_12",
        )
    )
    tasks: list[dict[str, Any]] = []
    for spec in pending:
        for start, stop in _chunk_ranges(spec):
            tasks.append({"spec": spec, "start": start, "stop": stop})
    expected: dict[str, int] = {}
    for task in tasks:
        expected[task["spec"]["name"]] = expected.get(task["spec"]["name"], 0) + 1
    collected: dict[str, list[dict[str, Any]]] = {}
    started = time.perf_counter()
    failures: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            name = task["spec"]["name"]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - keep evaluating the rest
                failures.append((name, repr(exc)))
                print("FAIL", name, repr(exc), flush=True)
                continue
            collected.setdefault(name, []).append(result)
            if len(collected[name]) != expected[name]:
                continue
            parts = sorted(collected.pop(name), key=lambda part: part["extra"]["chunk_start"])
            frame = pd.concat([part["frame"] for part in parts], ignore_index=True)
            episodes, summary = score_frame(frame, task["spec"]["level"])
            stats = None
            for part in parts:
                if part["bayesian_stats"] is not None:
                    stats = stats or {}
                    for key, value in part["bayesian_stats"].items():
                        stats[key] = stats.get(key, 0) + int(value)
            extra = {
                **parts[0]["extra"],
                "chunks": len(parts),
                "seconds": sum(float(part["extra"]["seconds"]) for part in parts),
            }
            extra.pop("chunk_start", None)
            extra.pop("chunk_stop", None)
            if stats is not None:
                extra["bayesian_stats"] = stats
            extra["config_path"] = task["spec"].get("config_path")
            extra["hyperparams"] = task["spec"].get("hyperparams")
            extra["reference"] = task["spec"].get("reference")
            extra["label"] = task["spec"].get("label")
            extra["dataset"] = parts[0]["extra"]["dataset"]
            write_policy_result(
                ROOT / "policies" / task["spec"]["level"] / name,
                policy_name=name,
                level_key=task["spec"]["level"],
                frame=frame,
                episodes=episodes,
                summary=summary,
                extra=extra,
            )
            primary = (
                summary["mean_weekly_trading_profit"]
                if task["spec"]["level"] in {"L0", "L1"}
                else summary["mean_terminal_wealth"]
            )
            print(
                f"SAVED {name} n={len(episodes)} primary={primary:.2f}",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    completed = sum(
        1
        for spec in specs
        if (ROOT / "policies" / spec["level"] / spec["name"] / "summary.json").exists()
        and (
            ROOT
            / "policies"
            / spec["level"]
            / spec["name"]
            / "episodes.csv.gz"
        ).exists()
    )
    (ROOT / "runtime.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": elapsed,
                "workers": args.workers,
                "policy_specs": len(specs),
                "evaluated": completed,
                "failures": failures,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if failures:
        print(f"FAILURES {len(failures)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
