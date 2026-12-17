"""Held-out test evaluation of the frozen candidates. Does not train or tune.

The manifest is written before any test scenario is generated. Completed
policy files are left in place and are not rerun.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from stable_baselines3 import DQN, PPO

from turnip.agents.dqn import DQNPolicy
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.ppo import PPOPolicy
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    release_shadowed_predict,
)
from turnip.agents.selling_only import rollout
from turnip.agents.trial_config import read_json, write_json
from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.bayes.policy import BayesianPolicy, BayesianPolicyStats
from turnip.eval_sets import SPLIT_SEEDS, build_split_set
from turnip.metrics import aggregate_episodes, cvar, paired_episode_difference

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parent
CONFIRM = REPO / "results" / "eval" / "multiseed_confirmation_seeds42_43_44_20261213"
MANIFEST = ROOT / "frozen_evaluation_manifest.json"
FAILURE = ROOT / "evaluation_failure.json"
BOOTSTRAP_SEED = 9001
BOOTSTRAP_DRAWS = 2000
L1_EPISODES = 500
L2_EPISODES = 200


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_path(slot: str, source: str | None) -> Path:
    trained = CONFIRM / "slots" / slot / "model.zip"
    if trained.is_file():
        return trained
    if source:
        path = Path(source)
        if path.is_file():
            return path
    raise FileNotFoundError(f"no model for {slot}")


def _timesteps(slot: str) -> int | None:
    path = CONFIRM / "slots" / slot / "integrity.json"
    if not path.exists():
        return None
    payload = read_json(path)
    value = payload.get("num_timesteps", payload.get("loaded_num_timesteps"))
    return None if value is None else int(value)


def _freeze() -> None:
    """Record the evaluation contract before any test scenario is built."""
    if MANIFEST.exists():
        print("manifest already frozen", flush=True)
        return
    frozen = read_json(CONFIRM / "frozen_configs.json")
    inventory = read_json(CONFIRM / "inventory.json")
    l1_source = (REPO / "results/eval/l1_preliminary_unified_20261212/run_eval.py").read_text(encoding="utf-8")
    for token in ("BAYES_SEED = 0", "BAYES_TRAJECTORIES = 512", "BAYES_KAPPA = 0.9"):
        if token not in l1_source:
            raise RuntimeError(f"L1 Bayesian source no longer contains {token}")
    reference_checks = {
        "l1_bayesian_b1": {
            "kappa": 0.9,
            "n_trajectories": 512,
            "prediction_seed": 0,
            "purchase_sizing": False,
            "propagate_across_weeks": True,
            "note": "Matches run_eval.py. One-week episodes discard the posterior in reset, so no cross-week update occurs.",
            "source": str(REPO / "results/eval/l1_preliminary_unified_20261212/run_eval.py"),
        },
        "l2_bayesian_a": read_json(
            REPO / "results/eval/l2_unified_preliminary_validation_100ep_20261212/bayesian_a.json"
        ),
        "l2_bayesian_b": read_json(
            REPO / "results/eval/l2_unified_preliminary_validation_100ep_20261212/bayesian_b.json"
        ),
    }
    for name, payload in reference_checks.items():
        if name == "l1_bayesian_b1":
            continue
        if not (
            payload["kappa"] == 0.9
            and payload["n_trajectories"] == 512
            and payload["prediction_seed"] == 0
            and payload["purchase_sizing"] is False
        ):
            raise RuntimeError(f"{name} does not match the frozen Bayesian settings")
    if reference_checks["l2_bayesian_a"]["propagate_across_weeks"] is not False:
        raise RuntimeError("Bayesian A does not reset to the stationary prior")
    if reference_checks["l2_bayesian_b"]["propagate_across_weeks"] is not True:
        raise RuntimeError("Bayesian B does not propagate the posterior")
    models = []
    for row in inventory["slots"]:
        path = _model_path(row["slot"], row.get("source_model"))
        level = row["level"]
        algorithm = row["algorithm"]
        models.append(
            {
                "slot": row["slot"],
                "level": level,
                "algorithm": algorithm,
                "seed": row["seed"],
                "training_mode": row["training_mode"],
                "path": str(path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "num_timesteps": _timesteps(row["slot"]),
                "hyperparams": frozen["candidates"][level][algorithm]["hyperparams"],
                "observation": frozen["candidates"][level][algorithm]["observation"],
                "observation_dimension": frozen["candidates"][level][algorithm]["observation_dimension"],
                "protocol": frozen["candidates"][level][algorithm]["training_mode"],
            }
        )
    if len(models) != 18 or {row["seed"] for row in models} != {42, 43, 44}:
        raise RuntimeError("the manifest does not contain all three seeds of every candidate")
    payload = {
        "confirmation_directory": str(CONFIRM),
        "frozen_configs_sha256": _sha256(CONFIRM / "frozen_configs.json"),
        "inventory_sha256": _sha256(CONFIRM / "inventory.json"),
        "candidates": frozen["candidates"],
        "models": models,
        "references": {
            "threshold": {"theta": 2.0, "levels": ["L1", "L2"]},
            "l1_bayesian_b1": reference_checks["l1_bayesian_b1"],
            "l2_bayesian_a": {
                "kappa": 0.9,
                "n_trajectories": 512,
                "prediction_seed": 0,
                "purchase_sizing": False,
                "propagate_across_weeks": False,
                "validated_source": str(
                    REPO / "results/eval/l2_unified_preliminary_validation_100ep_20261212/bayesian_a.json"
                ),
            },
            "l2_bayesian_b": {
                "kappa": 0.9,
                "n_trajectories": 512,
                "prediction_seed": 0,
                "purchase_sizing": False,
                "propagate_across_weeks": True,
                "validated_source": str(
                    REPO / "results/eval/l2_unified_preliminary_validation_100ep_20261212/bayesian_b.json"
                ),
            },
            "hindsight_full_buy": {
                "privileged": True,
                "deployable": False,
                "universal_optimal_upper_bound": False,
                "description": "Buys the full budget and sells at the week's maximum visible future price.",
            },
        },
        "evaluation": {
            "deterministic": True,
            "force_purchases": False,
            "force_liquidation": False,
            "bootstrap_resamples": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "primary_metric": {"L1": "mean weekly trading profit", "L2": "mean terminal wealth"},
            "cvar": {
                "L1": "mean of the worst ceil(0.05*n) weekly trading profits",
                "L2": "mean of the worst ceil(0.05*n) terminal-wealth values",
            },
            "purchase_fraction": "mean of spent/wealth_start over weeks",
            "planned_test_mechanism": "turnip.eval_sets.build_split_set('test')",
            "split_seeds": dict(SPLIT_SEEDS),
            "planned_scenarios": {
                "L1": {
                    "n_episodes": L1_EPISODES,
                    "n_weeks": 1,
                    "expected_name": "test_L1_1w",
                    "expected_scenario_seed": SPLIT_SEEDS["test"] * 100 + 1,
                },
                "L2": {
                    "n_episodes": L2_EPISODES,
                    "n_weeks": 4,
                    "expected_name": "test_L2_4w",
                    "expected_scenario_seed": SPLIT_SEEDS["test"] * 100 + 4,
                },
            },
            "streams_not_used_for_this_evaluation": {
                "train_split_seed": SPLIT_SEEDS["train"],
                "validation_split_seed": SPLIT_SEEDS["validation"],
                "validation_L1_scenario_seed": SPLIT_SEEDS["validation"] * 100 + 1,
                "validation_L2_scenario_seed": SPLIT_SEEDS["validation"] * 100 + 4,
            },
        },
        "recurrent_diagnostic": {
            "models": "the three frozen L2 Recurrent PPO checkpoints",
            "comparison": "carried weekly state versus reset at each Sunday",
            "role": "inference-time diagnostic, not a candidate for selection",
        },
    }
    write_json(MANIFEST, payload)
    print(f"FROZE {MANIFEST}", flush=True)


def _scenario(level: str):
    count = L1_EPISODES if level == "L1" else L2_EPISODES
    weeks = 1 if level == "L1" else 4
    test = build_split_set("test", level=level, n_weeks=weeks, n_episodes=count)
    validation = build_split_set("validation", level=level, n_weeks=weeks, n_episodes=count)
    train = build_split_set("train", level=level, n_weeks=weeks, n_episodes=count)
    planned = read_json(MANIFEST)["evaluation"]["planned_scenarios"][level]
    if test.name != planned["expected_name"] or int(test.seed) != int(planned["expected_scenario_seed"]):
        raise RuntimeError(f"{level} test scenario does not match the frozen manifest")
    if int(test.seed) == int(validation.seed) or np.array_equal(test.patterns, validation.patterns):
        raise RuntimeError(f"{level} test stream is not separate from validation")
    if int(test.seed) == int(train.seed) or np.array_equal(test.patterns, train.patterns):
        raise RuntimeError(f"{level} test stream is not separate from training")
    if test.n_episodes != count or test.n_weeks != weeks:
        raise RuntimeError(f"{level} test size changed")
    return test, int(validation.seed), int(train.seed)


def _verify_scenarios() -> tuple[dict[str, Any], dict[str, Any]]:
    payload: dict[str, Any] = {}
    scenarios: dict[str, Any] = {}
    for level in ("L1", "L2"):
        scenario, validation_seed, train_seed = _scenario(level)
        counts = np.bincount(scenario.patterns.reshape(-1), minlength=4)
        payload[level] = {
            "dataset": scenario.name,
            "scenario_seed": int(scenario.seed),
            "n_episodes": scenario.n_episodes,
            "n_weeks": scenario.n_weeks,
            "episode_ids": [0, scenario.n_episodes - 1],
            "pattern_counts": [int(count) for count in counts],
            "pattern_sha256": hashlib.sha256(scenario.patterns.tobytes()).hexdigest(),
            "validation_scenario_seed_not_used": validation_seed,
            "train_scenario_seed_not_used": train_seed,
            "separate_from_validation": True,
            "separate_from_train": True,
        }
        scenarios[level] = scenario
        print(
            f"SCENARIO {scenario.name} seed={scenario.seed} episodes={scenario.n_episodes}",
            flush=True,
        )
    write_json(ROOT / "test_scenario_metadata.json", payload)
    return payload, scenarios


def _score(episodes: pd.DataFrame, level: str) -> dict[str, Any]:
    wealth = episodes["terminal_wealth"].to_numpy(dtype=np.float64)
    profit = episodes["trading_profit"].to_numpy(dtype=np.float64)
    frequency = episodes["n_purchase_weeks"].to_numpy(dtype=np.float64) / episodes["n_weeks"].to_numpy(
        dtype=np.float64
    )
    primary = profit if level == "L1" else wealth
    return {
        "n_episodes": int(len(episodes)),
        "mean_weekly_trading_profit": float(profit.mean()) if level == "L1" else None,
        "mean_terminal_wealth": float(wealth.mean()),
        "mean_trading_profit": float(profit.mean()),
        "median_primary": float(np.median(primary)),
        "median_terminal_wealth": float(np.median(wealth)),
        "median_trading_profit": float(np.median(profit)),
        "sd_primary": float(np.std(primary, ddof=1)),
        "sd_terminal_wealth": float(np.std(wealth, ddof=1)),
        "sd_trading_profit": float(np.std(profit, ddof=1)),
        "losing_episode_share": float((profit < 0).mean()),
        "cvar5": float(cvar(primary, alpha=0.05)),
        "purchase_frequency": float(frequency.mean()),
        "purchase_fraction": float(episodes["average_purchase_fraction"].mean()),
        "mean_spoiled": float(episodes["total_spoiled"].to_numpy(dtype=np.float64).mean()),
        "does_not_purchase": bool(np.all(episodes["n_purchase_weeks"].to_numpy() == 0)),
        "positive_mean_trading_profit": bool(float(profit.mean()) > 0),
    }


def _sunday(actions: np.ndarray, level: str) -> list[int]:
    if level == "L1":
        chosen = actions[:, 0]
    else:
        chosen = actions.reshape(actions.shape[0], 52)[:, [0, 13, 26, 39]].reshape(-1)
    counts = np.bincount(chosen, minlength=5)
    return [int(count) for count in counts[:5]]


class _CarryAudit:
    def __init__(self, model) -> None:
        assert_predict_integrity(model)
        self.policy = RecurrentPPOPolicy(model)
        self.episodes = 0
        self.steps = 0
        self.week_boundaries = 0
        self.continued = 0
        self.ok = True

    def reset(self, info) -> None:
        self.policy.reset(info)
        self.episodes += 1
        self.step = 0

    def act(self, obs, info) -> int:
        phase = int(info["state"]["phase"])
        if self.step == 0:
            self.ok = self.ok and self.policy._episode_start and self.policy._state is None
        else:
            self.ok = self.ok and not self.policy._episode_start
            if phase == 0:
                self.week_boundaries += 1
                if self.policy._state is not None and not self.policy._episode_start:
                    self.continued += 1
                else:
                    self.ok = False
        action = int(self.policy.act(obs, info))
        self.step += 1
        self.steps += 1
        return action


class _WeeklyReset:
    """Inference-time reset of a trained recurrent policy at every Sunday."""

    def __init__(self, model) -> None:
        assert_predict_integrity(model)
        self.policy = RecurrentPPOPolicy(model)
        self.sunday_resets = 0

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        if int(info["state"]["phase"]) == 0:
            self.policy.reset(info)
            self.sunday_resets += 1
        return int(self.policy.act(obs, info))


def _load_rl(spec: dict[str, Any]):
    path = Path(spec["path"])
    if spec["algorithm"] == "dqn":
        model = DQN.load(path, env=make_dqn_env(spec["level"]), device="cpu")
        shadowed = False
    elif spec["algorithm"] == "ppo":
        model = PPO.load(path, env=make_ppo_env(spec["level"]), device="cpu")
        shadowed = False
    else:
        model = RecurrentPPO.load(path, env=make_ppo_env(spec["level"]), device="cpu")
        shadowed = "predict" in model.__dict__
        release_shadowed_predict(model)
        assert_predict_integrity(model)
    if list(model.observation_space.shape) != [spec["observation_dimension"]]:
        raise RuntimeError(f"{spec['slot']} observation changed")
    if int(model.seed) != int(spec["seed"]):
        raise RuntimeError(f"{spec['slot']} seed changed")
    if spec["num_timesteps"] is not None and int(model.num_timesteps) != int(spec["num_timesteps"]):
        raise RuntimeError(f"{spec['slot']} timestep counter changed")
    return model, shadowed


def _env(level: str, algorithm: str):
    if algorithm == "dqn":
        return make_dqn_env(level)
    return make_ppo_env(level)


def _play(env, factory, scenario, name: str):
    frame, actions = rollout(env, factory, scenario, name)
    expected = list(range(scenario.n_episodes))
    if sorted(frame["episode"].unique().tolist()) != expected:
        raise RuntimeError(f"{name} episode ids are not 0..{scenario.n_episodes - 1}")
    return frame, actions


def _store(name: str, level: str, frame: pd.DataFrame, actions: np.ndarray, extra: dict[str, Any]) -> None:
    folder = ROOT / "policies" / name
    folder.mkdir(parents=True, exist_ok=True)
    episodes = aggregate_episodes(frame, n_weeks=1 if level == "L1" else 4)
    episodes.to_csv(folder / "episodes.csv", index=False)
    metrics = _score(episodes, level)
    metrics.update(
        {
            "policy": name,
            "level": level,
            "sunday_actions": _sunday(actions, level),
            "dataset": extra["dataset"],
            "scenario_seed": extra["scenario_seed"],
            **extra,
        }
    )
    write_json(folder / "summary.json", metrics)
    print(
        f"SAVED {name} primary={metrics['mean_weekly_trading_profit'] if level == 'L1' else metrics['mean_terminal_wealth']:.2f}",
        flush=True,
    )


def _done(name: str) -> bool:
    return (ROOT / "policies" / name / "episodes.csv").exists() and (
        ROOT / "policies" / name / "summary.json"
    ).exists()


def _evaluate_rl(spec: dict[str, Any], scenario, meta: dict[str, Any]) -> None:
    if _done(spec["slot"]):
        print(f"KEEP {spec['slot']}", flush=True)
        return
    model, shadowed = _load_rl(spec)
    audit = _CarryAudit(model) if spec["algorithm"] == "ppo_recurrent" else None
    started = time.perf_counter()

    if spec["algorithm"] == "ppo_recurrent":
        shared = audit

        def factory():
            return _EpisodeView(shared)

    elif spec["algorithm"] == "dqn":

        def factory():
            return DQNPolicy(model)

    else:

        def factory():
            return PPOPolicy(model)

    frame, actions = _play(_env(spec["level"], spec["algorithm"]), factory, scenario, spec["slot"])
    elapsed = time.perf_counter() - started
    integrity = {
        "predict_shadow_before_safe_load": shadowed,
        "predict_attached_after_load": "predict" in model.__dict__,
        "num_timesteps": int(model.num_timesteps),
        "weights_modified": False,
    }
    if audit is not None:
        integrity.update(
            {
                "recurrent_state_ok": audit.ok,
                "episodes": audit.episodes,
                "steps": audit.steps,
                "internal_week_boundaries": audit.week_boundaries,
                "boundaries_continued": audit.continued,
                "predict_method": "predict_current_policy",
            }
        )
        if not audit.ok or "predict" in model.__dict__:
            raise RuntimeError(f"{spec['slot']} recurrent integrity failed")
        if spec["level"] == "L2" and audit.continued != audit.week_boundaries:
            raise RuntimeError(f"{spec['slot']} did not carry state across weeks")
    _store(
        spec["slot"],
        spec["level"],
        frame,
        actions,
        {
            "dataset": meta["dataset"],
            "scenario_seed": meta["scenario_seed"],
            "kind": "frozen_rl",
            "seed": spec["seed"],
            "algorithm": spec["algorithm"],
            "seconds": elapsed,
            "integrity": integrity,
            "privileged": False,
        },
    )


class _EpisodeView:
    """One episode view of a shared recurrent audit."""

    def __init__(self, audit: _CarryAudit) -> None:
        self.audit = audit

    def reset(self, info) -> None:
        self.audit.reset(info)

    def act(self, obs, info) -> int:
        return self.audit.act(obs, info)


def _reference_factory(name: str):
    if name.endswith("threshold"):
        return lambda: ThresholdPolicy(theta=2.0)
    if name == "l1_bayesian_b1":
        stats = BayesianPolicyStats()
        return (
            lambda: BayesianPolicy(
                kappa=0.9,
                n_trajectories=512,
                seed=0,
                purchase_sizing=False,
                propagate_across_weeks=True,
                stats=stats,
            ),
            stats,
        )
    if name == "l2_bayesian_a":
        stats = BayesianPolicyStats()
        return (
            lambda: BayesianPolicy(
                kappa=0.9,
                n_trajectories=512,
                seed=0,
                purchase_sizing=False,
                propagate_across_weeks=False,
                stats=stats,
            ),
            stats,
        )
    if name == "l2_bayesian_b":
        stats = BayesianPolicyStats()
        return (
            lambda: BayesianPolicy(
                kappa=0.9,
                n_trajectories=512,
                seed=0,
                purchase_sizing=False,
                propagate_across_weeks=True,
                stats=stats,
            ),
            stats,
        )
    if name.endswith("hindsight"):
        return lambda: HindsightPolicy()
    raise KeyError(name)


def _evaluate_reference(name: str, level: str, scenario, meta: dict[str, Any]) -> None:
    if _done(name):
        print(f"KEEP {name}", flush=True)
        return
    built = _reference_factory(name)
    stats = None
    if isinstance(built, tuple):
        factory, stats = built
    else:
        factory = built
    started = time.perf_counter()
    frame, actions = _play(make_ppo_env(level), factory, scenario, name)
    extra = {
        "dataset": meta["dataset"],
        "scenario_seed": meta["scenario_seed"],
        "kind": "reference",
        "seconds": time.perf_counter() - started,
        "privileged": name.endswith("hindsight"),
        "deployable": not name.endswith("hindsight"),
    }
    if stats is not None:
        extra["bayesian_stats"] = {
            "prediction_calls": stats.prediction_calls,
            "prior_propagations": stats.prior_propagations,
            "stationary_recoveries": stats.stationary_recoveries,
            "zero_posterior_events": stats.zero_posterior_events,
        }
    _store(name, level, frame, actions, extra)


def _evaluate_reset(spec: dict[str, Any], scenario, meta: dict[str, Any]) -> None:
    name = spec["slot"] + "_weekly_reset"
    if _done(name):
        print(f"KEEP {name}", flush=True)
        return
    model, _shadowed = _load_rl(spec)
    policy = _WeeklyReset(model)
    started = time.perf_counter()

    def factory():
        return _ResetView(policy)

    frame, actions = _play(make_ppo_env("L2"), factory, scenario, name)
    _store(
        name,
        "L2",
        frame,
        actions,
        {
            "dataset": meta["dataset"],
            "scenario_seed": meta["scenario_seed"],
            "kind": "recurrent_reset_diagnostic",
            "seed": spec["seed"],
            "algorithm": "ppo_recurrent",
            "seconds": time.perf_counter() - started,
            "sunday_resets": policy.sunday_resets,
            "privileged": False,
            "selection_candidate": False,
        },
    )


class _ResetView:
    def __init__(self, policy: _WeeklyReset) -> None:
        self.policy = policy

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        return self.policy.act(obs, info)


def _primary(summary: dict[str, Any]) -> float:
    if summary["level"] == "L1":
        return float(summary["mean_weekly_trading_profit"])
    return float(summary["mean_terminal_wealth"])


def _column(level: str) -> str:
    return "trading_profit" if level == "L1" else "terminal_wealth"


def _pair(left: pd.DataFrame, right: pd.DataFrame, column: str) -> dict[str, Any]:
    result = paired_episode_difference(
        left, right, column=column, n_boot=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )
    result["interpretation"] = (
        "scenario-level variation for these fixed policies on the held-out episodes; "
        "not uncertainty across training seeds"
    )
    return result


def _equal_weight(frames: list[pd.DataFrame], column: str) -> pd.DataFrame:
    merged = frames[0][["episode", column]].rename(columns={column: "s0"})
    for index, frame in enumerate(frames[1:], start=1):
        merged = merged.merge(frame[["episode", column]], on="episode").rename(columns={column: f"s{index}"})
    values = merged[[f"s{index}" for index in range(len(frames))]].to_numpy(dtype=np.float64)
    return pd.DataFrame({"episode": merged["episode"], column: values.mean(axis=1)})


def _analyze(models: list[dict[str, Any]]) -> None:
    summaries = []
    for folder in sorted((ROOT / "policies").iterdir()):
        path = folder / "summary.json"
        if path.exists():
            summaries.append(read_json(path))
    write_json(ROOT / "tables" / "all_summaries.json", {"summaries": summaries})
    rows = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for spec in models:
        summary = read_json(ROOT / "policies" / spec["slot"] / "summary.json")
        groups.setdefault((spec["level"], spec["algorithm"]), []).append(summary)
        rows.append(summary)
    aggregate = []
    for key, members in groups.items():
        members = sorted(members, key=lambda item: item["seed"])
        values = np.asarray([_primary(item) for item in members], dtype=np.float64)
        profits = np.asarray([item["mean_trading_profit"] for item in members], dtype=np.float64)
        aggregate.append(
            {
                "level": key[0],
                "algorithm": key[1],
                "seeds": [item["seed"] for item in members],
                "per_seed_primary": [float(value) for value in values],
                "mean_across_seeds": float(values.mean()),
                "sample_sd_across_seeds": float(values.std(ddof=1)),
                "min_seed": float(values.min()),
                "max_seed": float(values.max()),
                "per_seed_trading_profit": [float(value) for value in profits],
                "mean_trading_profit_across_seeds": float(profits.mean()),
                "sample_sd_trading_profit_across_seeds": float(profits.std(ddof=1)),
                "seeds_that_purchase": int(sum(not item["does_not_purchase"] for item in members)),
                "seeds_with_positive_mean_trading_profit": int(
                    sum(item["positive_mean_trading_profit"] for item in members)
                ),
                "variability": "sample statistics across the three fixed training seeds, not a confidence interval",
            }
        )
    paired = []
    references = {
        "L1": ["l1_threshold", "l1_bayesian_b1"],
        "L2": ["l2_threshold", "l2_bayesian_a", "l2_bayesian_b"],
    }
    for spec in models:
        episodes = pd.read_csv(ROOT / "policies" / spec["slot"] / "episodes.csv")
        column = _column(spec["level"])
        for reference in references[spec["level"]]:
            other = pd.read_csv(ROOT / "policies" / reference / "episodes.csv")
            result = _pair(episodes, other, column)
            result.update({"policy": spec["slot"], "reference": reference, "column": column, "kind": "one_seed"})
            paired.append(result)
        if spec["level"] == "L2":
            profit = _pair(
                episodes,
                pd.read_csv(ROOT / "policies" / "l2_threshold" / "episodes.csv"),
                "trading_profit",
            )
            profit.update({"policy": spec["slot"], "reference": "l2_threshold", "column": "trading_profit", "kind": "one_seed"})
            paired.append(profit)
    for level, algorithm in groups:
        members = sorted(groups[(level, algorithm)], key=lambda item: item["seed"])
        frames = [pd.read_csv(ROOT / "policies" / item["policy"] / "episodes.csv") for item in members]
        column = _column(level)
        mixture = _equal_weight(frames, column)
        for reference in references[level]:
            result = _pair(mixture, pd.read_csv(ROOT / "policies" / reference / "episodes.csv"), column)
            result.update(
                {
                    "policy": f"{level}_{algorithm}_equal_weight_of_seeds_42_43_44",
                    "reference": reference,
                    "column": column,
                    "kind": "equal_weight_of_three_fixed_policies",
                    "interpretation": (
                        "scenario-level interval for the equal-weight mean of these three "
                        "fixed trained policies; conditional on those policies, not uncertainty "
                        "across training seeds"
                    ),
                }
            )
            paired.append(result)
    bayes = _pair(
        pd.read_csv(ROOT / "policies" / "l2_bayesian_b" / "episodes.csv"),
        pd.read_csv(ROOT / "policies" / "l2_bayesian_a" / "episodes.csv"),
        "terminal_wealth",
    )
    bayes.update({"policy": "l2_bayesian_b", "reference": "l2_bayesian_a", "column": "terminal_wealth", "kind": "bayesian_memory"})
    profit_gap = _pair(
        pd.read_csv(ROOT / "policies" / "l2_bayesian_b" / "episodes.csv"),
        pd.read_csv(ROOT / "policies" / "l2_bayesian_a" / "episodes.csv"),
        "trading_profit",
    )
    profit_gap.update(
        {"policy": "l2_bayesian_b", "reference": "l2_bayesian_a", "column": "trading_profit", "kind": "bayesian_memory"}
    )
    diagnostic = []
    for seed in (42, 43, 44):
        carried = pd.read_csv(ROOT / "policies" / f"l2_ppo_recurrent_seed{seed}" / "episodes.csv")
        reset = pd.read_csv(ROOT / "policies" / f"l2_ppo_recurrent_seed{seed}_weekly_reset" / "episodes.csv")
        result = _pair(carried, reset, "terminal_wealth")
        result.update({"seed": seed, "comparison": "carried_state_minus_weekly_reset", "column": "terminal_wealth"})
        diagnostic.append(result)
    mixture_carried = _equal_weight(
        [pd.read_csv(ROOT / "policies" / f"l2_ppo_recurrent_seed{seed}" / "episodes.csv") for seed in (42, 43, 44)],
        "terminal_wealth",
    )
    mixture_reset = _equal_weight(
        [
            pd.read_csv(ROOT / "policies" / f"l2_ppo_recurrent_seed{seed}_weekly_reset" / "episodes.csv")
            for seed in (42, 43, 44)
        ],
        "terminal_wealth",
    )
    pooled = _pair(mixture_carried, mixture_reset, "terminal_wealth")
    pooled.update(
        {
            "comparison": "equal_weight_carried_minus_equal_weight_reset",
            "interpretation": (
                "scenario-level difference for these three fixed models; resetting state "
                "is an inference-time intervention, not a comparison of separately trained architectures"
            ),
        }
    )
    diagnostic.append(pooled)
    (ROOT / "tables").mkdir(exist_ok=True)
    per_policy = pd.DataFrame(summaries)
    per_policy.to_csv(ROOT / "tables" / "per_policy.csv", index=False)
    keep = [
        "policy",
        "level",
        "algorithm",
        "seed",
        "kind",
        "mean_weekly_trading_profit",
        "mean_terminal_wealth",
        "mean_trading_profit",
        "median_primary",
        "median_terminal_wealth",
        "median_trading_profit",
        "sd_primary",
        "sd_terminal_wealth",
        "sd_trading_profit",
        "losing_episode_share",
        "cvar5",
        "purchase_frequency",
        "purchase_fraction",
        "mean_spoiled",
        "does_not_purchase",
        "positive_mean_trading_profit",
        "seconds",
        "sunday_actions",
        "privileged",
    ]
    present = [column for column in keep if column in per_policy.columns]
    per_policy.loc[per_policy["level"] == "L1", present].to_csv(ROOT / "tables" / "l1_per_seed.csv", index=False)
    per_policy.loc[per_policy["level"] == "L2", present].to_csv(ROOT / "tables" / "l2_per_seed.csv", index=False)
    pd.DataFrame(aggregate).to_csv(ROOT / "tables" / "across_seeds.csv", index=False)
    write_json(ROOT / "tables" / "across_seeds.json", {"groups": aggregate})
    write_json(ROOT / "tables" / "paired_comparisons.json", {"bootstrap_seed": BOOTSTRAP_SEED, "n_boot": BOOTSTRAP_DRAWS, "comparisons": paired})
    pd.DataFrame(
        [{key: value for key, value in row.items() if not isinstance(value, (dict, list))} for row in paired]
    ).to_csv(ROOT / "tables" / "paired_comparisons.csv", index=False)
    write_json(
        ROOT / "tables" / "bayesian_memory.json",
        {"terminal_wealth": bayes, "trading_profit": profit_gap},
    )
    write_json(ROOT / "tables" / "recurrent_diagnostic.json", {"comparisons": diagnostic})
    print("ANALYSIS written", flush=True)


def _checkpoint_means(directory: Path) -> list[tuple[int, float]]:
    rows = []
    for path in directory.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", payload)
        steps = payload.get("actual_timesteps", payload.get("steps"))
        value = None
        if isinstance(metrics, dict):
            value = metrics.get("mean", metrics.get("mean_terminal_wealth"))
        if steps is not None and value is not None:
            rows.append((int(steps), float(value)))
    return sorted(rows)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 200,
        }
    )


def _save(fig, name: str) -> None:
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png")
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def _figures() -> None:
    _style()
    table = pd.read_csv(ROOT / "tables" / "per_policy.csv")
    colors = {
        "dqn": "#1f77b4",
        "ppo": "#ff7f0e",
        "ppo_recurrent": "#2ca02c",
        "threshold": "#7f7f7f",
        "bayesian_b1": "#9467bd",
        "bayesian_a": "#9467bd",
        "bayesian_b": "#8c564b",
        "hindsight": "#d62728",
    }

    def _display(policy: str) -> str:
        names = {
            "l1_threshold": "Threshold",
            "l2_threshold": "Threshold",
            "l1_bayesian_b1": "Bayesian B1",
            "l2_bayesian_a": "Bayesian A",
            "l2_bayesian_b": "Bayesian B",
            "l1_hindsight": "Hindsight (privileged)",
            "l2_hindsight": "Hindsight (privileged)",
        }
        if policy in names:
            return names[policy]
        text = policy
        for prefix in ("l1_", "l2_"):
            if text.startswith(prefix):
                text = text[len(prefix) :]
        text = text.replace("ppo_recurrent", "Recurrent PPO")
        text = text.replace("dqn", "DQN").replace("ppo", "PPO").replace("_seed", " ")
        return text.replace("_", " ")

    def _family(policy: str, algorithm: object) -> str:
        if policy.endswith("hindsight"):
            return "hindsight"
        if "bayesian_b1" in policy:
            return "bayesian_b1"
        if policy.endswith("bayesian_a"):
            return "bayesian_a"
        if policy.endswith("bayesian_b"):
            return "bayesian_b"
        if policy.endswith("threshold"):
            return "threshold"
        return str(algorithm)

    def _comparison(level: str, column: str, ylabel: str, filename: str) -> None:
        order = {
            "L1": [
                "l1_dqn_seed42",
                "l1_dqn_seed43",
                "l1_dqn_seed44",
                "l1_ppo_seed42",
                "l1_ppo_seed43",
                "l1_ppo_seed44",
                "l1_ppo_recurrent_seed42",
                "l1_ppo_recurrent_seed43",
                "l1_ppo_recurrent_seed44",
                "l1_threshold",
                "l1_bayesian_b1",
                "l1_hindsight",
            ],
            "L2": [
                "l2_dqn_seed42",
                "l2_dqn_seed43",
                "l2_dqn_seed44",
                "l2_ppo_seed42",
                "l2_ppo_seed43",
                "l2_ppo_seed44",
                "l2_ppo_recurrent_seed42",
                "l2_ppo_recurrent_seed43",
                "l2_ppo_recurrent_seed44",
                "l2_threshold",
                "l2_bayesian_a",
                "l2_bayesian_b",
                "l2_hindsight",
            ],
        }[level]
        chosen = table.set_index("policy").loc[order]
        fig, ax = plt.subplots(figsize=(11, 5.6))
        ax.bar(
            range(len(order)),
            chosen[column],
            color=[colors[_family(name, chosen.loc[name, "algorithm"])] for name in order],
        )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([_display(name) for name in order], rotation=55, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{level} held-out test")
        if level == "L2" and column == "mean_terminal_wealth":
            ax.axhline(115000, color="black", linewidth=0.8, linestyle="--", label="No-trade wealth 115,000")
            ax.legend()
        _save(fig, filename)

    _comparison("L1", "mean_weekly_trading_profit", "Mean weekly trading profit (bells)", "l1_test_profit")
    _comparison("L2", "mean_terminal_wealth", "Mean terminal wealth (bells)", "l2_test_wealth")

    rl = table.loc[table["kind"] == "frozen_rl"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, level, column, ylabel in (
        (axes[0], "L1", "mean_weekly_trading_profit", "Mean weekly trading profit (bells)"),
        (axes[1], "L2", "mean_terminal_wealth", "Mean terminal wealth (bells)"),
    ):
        subset = rl.loc[rl["level"] == level]
        for algorithm, group in subset.groupby("algorithm"):
            ax.plot(group["seed"], group[column], marker="o", label=algorithm, color=colors[algorithm])
        ax.set_xticks([42, 43, 44])
        ax.set_xlabel("Training seed")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{level} held-out test by training seed")
        ax.legend()
    _save(fig, "test_results_by_seed")

    aggregate = read_json(ROOT / "tables" / "across_seeds.json")["groups"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, level in zip(axes, ("L1", "L2"), strict=True):
        rows = [row for row in aggregate if row["level"] == level]
        means = [row["mean_across_seeds"] for row in rows]
        errors = [row["sample_sd_across_seeds"] for row in rows]
        ax.bar(range(len(rows)), means, yerr=errors, capsize=4, color=[colors[row["algorithm"]] for row in rows])
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([row["algorithm"] for row in rows])
        ax.set_title(f"{level} mean across seeds 42–44")
        ax.set_ylabel("Primary metric (bells)")
    _save(fig, "test_across_seed_mean_sd")

    risk = table.loc[table["kind"].isin(["frozen_rl", "reference"])].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row_index, level in enumerate(("L1", "L2")):
        subset = risk.loc[risk["level"] == level]
        labels = [_display(str(name)) for name in subset["policy"]]
        axes[row_index, 0].bar(range(len(subset)), subset["losing_episode_share"], color="#4c78a8")
        axes[row_index, 1].bar(range(len(subset)), subset["cvar5"], color="#e45756")
        for column in (0, 1):
            axes[row_index, column].set_xticks(range(len(labels)))
            axes[row_index, column].set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
        axes[row_index, 0].set_ylabel("Share of episodes")
        axes[row_index, 0].set_title(f"{level} losing-episode share")
        axes[row_index, 1].set_ylabel("Bells")
        cvar_note = "weekly trading profit" if level == "L1" else "terminal wealth"
        axes[row_index, 1].set_title(f"{level} CVaR 5% of {cvar_note}")
    _save(fig, "test_risk")

    fig, ax = plt.subplots(figsize=(8, 5))
    series = {
        "L2 DQN lr 0.0003 (validation)": REPO
        / "results/eval/l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/lr-3e-4/checkpoints",
        "L2 PPO ent 0.05 (validation)": REPO
        / "results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05/checkpoints",
        "L2 Recurrent PPO ent 0 (validation)": REPO
        / "results/eval/l2_recurrent_ppo_direct_200k_validation_100ep_20261212/checkpoints",
    }
    for label, directory in series.items():
        points = _checkpoint_means(directory)
        if points:
            ax.plot([item[0] for item in points], [item[1] for item in points], marker="o", label=label)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Validation mean terminal wealth (bells)")
    ax.set_title("Representative validation learning curves, seed 42")
    ax.legend()
    _save(fig, "validation_training_curves")

    def _saved_terminal_wealth(summary_path: Path) -> float:
        payload = read_json(summary_path)
        checkpoint = json.loads(Path(payload["final_metrics"]["path"]).read_text(encoding="utf-8"))
        metrics = checkpoint["metrics"]
        if "mean" in metrics:
            return float(metrics["mean"])
        if "mean_terminal_wealth" in metrics:
            return float(metrics["mean_terminal_wealth"])
        raise KeyError(f"{summary_path} checkpoint has no terminal-wealth mean")

    eval_root = REPO / "results" / "eval"
    hyper_groups = [
        (
            "PPO entropy, validation",
            [
                ("ent 0.01", eval_root / "l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p01/summary.json", False),
                ("ent 0.05\ncandidate", eval_root / "l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05/summary.json", True),
                ("ent 0.10", eval_root / "l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p10/summary.json", False),
            ],
        ),
        (
            "PPO learning rate, validation",
            [
                ("lr 0.0003\ncandidate", eval_root / "l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05/summary.json", True),
                ("lr 0.0001", eval_root / "l2_ppo_lr_1e-4_5e-5_ent0p05_direct_200k_seed42_20261212/lr-1e-4/summary.json", False),
                ("lr 0.00005", eval_root / "l2_ppo_lr_1e-4_5e-5_ent0p05_direct_200k_seed42_20261212/lr-5e-5/summary.json", False),
            ],
        ),
        (
            "DQN, validation",
            [
                ("lr 0.00005", eval_root / "l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/lr-5e-5/summary.json", False),
                ("lr 0.0003\nexplore 0.3\ncandidate", eval_root / "l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/lr-3e-4/summary.json", True),
                ("explore 0.1", eval_root / "l2_dqn_explore_0p1_0p5_lr3e-4_direct_200k_seed42_20261213/explore-0p1/summary.json", False),
                ("explore 0.5", eval_root / "l2_dqn_explore_0p1_0p5_lr3e-4_direct_200k_seed42_20261213/explore-0p5/summary.json", False),
            ],
        ),
        (
            "Recurrent PPO entropy, validation",
            [
                ("ent 0\ncandidate", None, True),
                ("ent 0.05", eval_root / "l2_recurrent_ppo_ent0p05_direct_200k_seed42_20261213/ent-0p05/summary.json", False),
            ],
        ),
    ]
    historical_recurrent = float(
        json.loads(
            (
                eval_root / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212/checkpoints/step_200064.json"
            ).read_text(encoding="utf-8")
        )["metrics"]["mean_terminal_wealth"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, items) in zip(axes.ravel(), hyper_groups, strict=True):
        values = []
        for _label, path, _candidate in items:
            if path is None:
                values.append(historical_recurrent)
            else:
                values.append(_saved_terminal_wealth(path))
        ax.bar(
            range(len(items)),
            values,
            color=["#2ca02c" if item[2] else "#9ecae1" for item in items],
        )
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([item[0] for item in items], fontsize=8)
        ax.set_ylabel("Validation mean terminal wealth")
        ax.set_title(title)
        ax.axhline(115000, color="black", linewidth=0.6, linestyle="--")
    fig.suptitle("Validation hyperparameter search, seed 42. Not a held-out test result.", fontsize=12)
    _save(fig, "validation_hyperparameters")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    l1_pairs = [
        ("DQN", "summary_dqn_direct.json", "summary_dqn_curriculum.json"),
        ("PPO", "summary_ppo_direct.json", "summary_ppo_curriculum.json"),
        ("Recurrent PPO", "summary_recurrent_ppo_direct.json", "summary_recurrent_ppo_curriculum.json"),
    ]
    l1_root = REPO / "results/eval/l1_preliminary_unified_20261212"
    direct_l1 = [float(read_json(l1_root / direct)["mean_profit_bells"]) for _name, direct, _curr in l1_pairs]
    curr_l1 = [float(read_json(l1_root / curr)["mean_profit_bells"]) for _name, _direct, curr in l1_pairs]
    x = np.arange(len(l1_pairs))
    axes[0].bar(x - 0.18, direct_l1, width=0.36, label="Direct", color="#9ecae1")
    axes[0].bar(x + 0.18, curr_l1, width=0.36, label="Curriculum", color="#2171b5")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name for name, _direct, _curr in l1_pairs])
    axes[0].set_ylabel("Mean weekly trading profit (bells)")
    axes[0].set_title("L1 validation, seed 42")
    axes[0].legend()
    unified = pd.read_csv(REPO / "results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_summary.csv")
    l2_pairs = [
        ("DQN", "dqn", "dqn_curriculum"),
        ("PPO", "ppo", "ppo_curriculum"),
        ("Recurrent PPO", "ppo_recurrent", "ppo_recurrent_curriculum"),
    ]
    direct_l2 = [
        float(unified.loc[unified["policy"] == direct, "mean_terminal_wealth"].iloc[0])
        for _name, direct, _curr in l2_pairs
    ]
    curr_l2 = [
        float(unified.loc[unified["policy"] == curr, "mean_terminal_wealth"].iloc[0])
        for _name, _direct, curr in l2_pairs
    ]
    axes[1].bar(x - 0.18, direct_l2, width=0.36, label="Direct", color="#a1d99b")
    axes[1].bar(x + 0.18, curr_l2, width=0.36, label="Curriculum", color="#238b45")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([name for name, _direct, _curr in l2_pairs])
    axes[1].set_ylabel("Mean terminal wealth (bells)")
    axes[1].set_title("L2 validation, seed 42")
    axes[1].legend()
    fig.suptitle("Validation only: curriculum versus direct training. Not a held-out test result.", fontsize=12)
    _save(fig, "validation_curriculum_vs_direct")

    bayes_a = read_json(ROOT / "policies" / "l2_bayesian_a" / "summary.json")
    bayes_b = read_json(ROOT / "policies" / "l2_bayesian_b" / "summary.json")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(
        ["Bayesian A\nstationary each week", "Bayesian B\ncross-week posterior"],
        [bayes_a["mean_terminal_wealth"], bayes_b["mean_terminal_wealth"]],
        color=["#9467bd", "#8c564b"],
    )
    ax.set_ylabel("Held-out mean terminal wealth (bells)")
    ax.set_title("L2 test: Bayesian cross-week memory")
    _save(fig, "test_bayesian_memory")

    diagnostic = read_json(ROOT / "tables" / "recurrent_diagnostic.json")["comparisons"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    seed_rows = [row for row in diagnostic if "seed" in row]
    ax.bar(
        [f"seed {row['seed']}" for row in seed_rows] + ["equal-weight"],
        [row["mean_diff"] for row in seed_rows] + [diagnostic[-1]["mean_diff"]],
        color="#2ca02c",
    )
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Terminal wealth: carried minus weekly reset (bells)")
    ax.set_title("L2 test diagnostic: reset recurrent state each Sunday")
    _save(fig, "test_recurrent_reset_diagnostic")
    print("FIGURES written", flush=True)


def _reproduce() -> None:
    text = "\n".join(
        [
            "Run from the repository root after the confirmation artifacts exist.",
            "The script does not call model.learn().",
            "A frozen manifest is written before test scenarios are built.",
            "Completed policy directories are not evaluated again.",
            "",
            ".\\.venv\\Scripts\\python.exe -u results\\eval\\final_heldout_test_l1_l2_20261213\\run_heldout.py",
            "",
        ]
    )
    (ROOT / "REPRODUCE.txt").write_text(text, encoding="utf-8")


def main() -> None:
    if FAILURE.exists():
        raise SystemExit(f"evaluation already failed; see {FAILURE}")
    _reproduce()
    _freeze()
    if not MANIFEST.exists():
        raise SystemExit("manifest was not frozen")
    manifest = read_json(MANIFEST)
    started = time.perf_counter()
    try:
        metadata, cached = _verify_scenarios()
        for spec in manifest["models"]:
            _evaluate_rl(spec, cached[spec["level"]], metadata[spec["level"]])
        for name, level in (
            ("l1_threshold", "L1"),
            ("l1_bayesian_b1", "L1"),
            ("l1_hindsight", "L1"),
            ("l2_threshold", "L2"),
            ("l2_bayesian_a", "L2"),
            ("l2_bayesian_b", "L2"),
            ("l2_hindsight", "L2"),
        ):
            _evaluate_reference(name, level, cached[level], metadata[level])
        for spec in manifest["models"]:
            if spec["level"] == "L2" and spec["algorithm"] == "ppo_recurrent":
                _evaluate_reset(spec, cached["L2"], metadata["L2"])
        _analyze(manifest["models"])
        _figures()
        write_json(
            ROOT / "runtime.json",
            {
                "wall_seconds": time.perf_counter() - started,
                "policies": {
                    path.parent.name: read_json(path).get("seconds")
                    for path in (ROOT / "policies").glob("*/summary.json")
                },
            },
        )
    except Exception:
        write_json(FAILURE, {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
