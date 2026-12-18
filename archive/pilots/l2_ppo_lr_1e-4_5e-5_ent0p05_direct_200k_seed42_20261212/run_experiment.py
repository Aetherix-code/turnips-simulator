"""Two direct L2 PPO trials that change only the learning rate.

Both use ent_coef 0.05. Every checkpoint scores validation episodes 0-99.
Model files and per-episode results are kept at the 100k, 150k, and final
rollout boundaries. The learning-rate 0.0003 reference is not retrained.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from turnip.agents.hyperparams import PPOHyperparams
from turnip.agents.ppo import TRAIN_METRIC_KEYS, PPOPolicy, action_probabilities, make_train_env
from turnip.agents.trial_config import (
    TrialConfig,
    effective_hyperparams,
    read_json,
    validation_slice,
    write_json,
)
from turnip.agents.trial_eval import preserve_training_state
from turnip.agents.trial_runner import TrialRunner, execute_learn
from turnip.metrics import aggregate_episodes, paired_episode_difference
from turnip.rollout import run_policy

ROOT = Path(__file__).resolve().parent
HORIZON = 200_000
MILESTONES = [25_000, 50_000, 100_000, 150_000, 200_000]
SAVE_MILESTONES = {100_000, 150_000, 200_000}
N_EVAL = 100
TRIALS = (
    ("lr-1e-4", 0.0001),
    ("lr-5e-5", 0.00005),
)
REFERENCE_DIR = Path(
    "results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05"
)
BASELINE_EPISODES = Path(
    "results/eval/l2_ppo_direct_200k_validation_100ep_20261212/episodes_final.csv"
)
UNIFIED_EPISODES = Path(
    "results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_episodes.csv"
)
COMPARISON_POLICIES = (
    "ppo",
    "threshold",
    "dqn",
    "dqn_curriculum",
    "ppo_recurrent",
    "bayesian_a",
)
SLOT_NAMES = (
    "monday_am",
    "monday_pm",
    "tuesday_am",
    "tuesday_pm",
    "wednesday_am",
    "wednesday_pm",
    "thursday_am",
    "thursday_pm",
    "friday_am",
    "friday_pm",
    "saturday_am",
    "saturday_pm",
)


def _config(name: str, learning_rate: float) -> TrialConfig:
    return TrialConfig(
        algorithm="ppo",
        level="L2",
        seed=42,
        hyperparams={"learning_rate": learning_rate, "ent_coef": 0.05},
        total_timesteps=HORIZON,
        milestones=MILESTONES,
        n_validation_episodes=N_EVAL,
        validation_offset=0,
        trial_id=name,
        output_dir=ROOT / name,
    )


def _logged(model) -> dict[str, float | None]:
    logger = getattr(model, "_logger", None)
    values = {} if logger is None else logger.name_to_value
    payload: dict[str, float | None] = {}
    for key in TRAIN_METRIC_KEYS:
        payload[key] = float(values[key]) if key in values else None
    entropy_loss = payload.get("train/entropy_loss")
    payload["entropy"] = None if entropy_loss is None else float(-entropy_loss)
    return payload


def _save_clean(model, path: Path) -> None:
    """Save without pickling the temporary train, collect, or learn wrappers."""
    hidden = {
        name: model.__dict__.pop(name)
        for name in ("learn", "train", "collect_rollouts", "predict")
        if name in model.__dict__
    }
    try:
        model.save(path)
        if "predict" in model.__dict__:
            raise RuntimeError("model.predict was attached while saving")
    finally:
        model.__dict__.update(hidden)


def _parameters(model) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.policy.state_dict().items()}


class _Collector:
    """Shared across episodes. ``run_policy`` builds a new policy object each episode."""

    def __init__(self) -> None:
        self.actions: list[int] = []
        self.sundays: list[dict[str, Any]] = []
        self.sell_counts = np.zeros((12, 5), dtype=np.int64)
        self.positive_sell_counts = np.zeros(5, dtype=np.int64)
        self.positive_sell_decisions = 0
        self.saturday_decisions = 0
        self.saturday_with_inventory = 0
        self.saturday_not_liquidated = 0


class _TracePolicy:
    def __init__(self, model, collector: _Collector) -> None:
        self.policy = PPOPolicy(model)
        self.collector = collector

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        action = int(self.policy.act(obs, info))
        collector = self.collector
        collector.actions.append(action)
        state = info.get("state")
        if not isinstance(state, dict):
            return action
        phase = int(state.get("phase", -1))
        if phase == 0:
            collector.sundays.append(
                {
                    "week_index": int(state["week_index"]),
                    "action": action,
                    "observation": np.array(obs, copy=True),
                }
            )
            return action
        slot = phase - 1
        if 0 <= slot < 12 and 0 <= action < 5:
            collector.sell_counts[slot, action] += 1
            held = int(state["held"])
            if held > 0:
                collector.positive_sell_counts[action] += 1
                collector.positive_sell_decisions += 1
            if slot == 11:
                collector.saturday_decisions += 1
                if held > 0:
                    collector.saturday_with_inventory += 1
                    remaining = held - (held * action) // 4
                    if remaining > 0:
                        collector.saturday_not_liquidated += 1
        return action


def _rollout(model, name: str):
    env = make_train_env("L2")
    scenario = validation_slice("L2", N_EVAL, 0)
    collector = _Collector()

    def factory():
        return _TracePolicy(model, collector)

    def run():
        frame = run_policy(env, factory, scenario, policy_name=name)
        episodes = aggregate_episodes(frame, n_weeks=4)
        sunday = _sunday_by_week(model, collector.sundays)
        return episodes, sunday

    episodes, sunday = preserve_training_state(model, run)
    return episodes, collector, sunday, int(scenario.seed), scenario.name


def _sunday_by_week(model, sundays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for week in range(4):
        chosen = [row for row in sundays if row["week_index"] == week]
        counts = np.bincount([row["action"] for row in chosen], minlength=5)
        probabilities = action_probabilities(
            model, np.stack([row["observation"] for row in chosen])
        ).mean(axis=0)
        rows.append(
            {
                "week_index": week,
                "n_sundays": int(len(chosen)),
                "action_counts": [int(count) for count in counts[:5]],
                "mean_action_probabilities": [float(value) for value in probabilities],
            }
        )
    return rows


def _selling_report(collector: _Collector, mean_spoiled: float) -> dict[str, Any]:
    saturday = collector.saturday_decisions
    held = collector.saturday_with_inventory
    left = collector.saturday_not_liquidated
    return {
        "auto_liquidate_last_slot": False,
        "selling_rules_modified": False,
        "denominator": "100 episodes x 4 weeks",
        "slots": [
            {
                "slot": index,
                "name": SLOT_NAMES[index],
                "action_counts": [int(count) for count in collector.sell_counts[index]],
            }
            for index in range(12)
        ],
        "positive_inventory_action_counts": [
            int(count) for count in collector.positive_sell_counts
        ],
        "positive_inventory_decisions": int(collector.positive_sell_decisions),
        "saturday_pm_decisions": int(saturday),
        "saturday_pm_positive_inventory": int(held),
        "saturday_pm_positive_inventory_share": float(held / saturday) if saturday else None,
        "saturday_pm_not_liquidated": int(left),
        "saturday_pm_not_liquidated_share": float(left / saturday) if saturday else None,
        "saturday_pm_not_liquidated_given_inventory": float(left / held) if held else None,
        "mean_spoiled": float(mean_spoiled),
    }


class _Probe:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.counts = {
            "learn_calls": 0,
            "learn_kwargs": [],
            "real_rollouts": 0,
            "train_calls": 0,
            "optimizer_steps": 0,
        }
        self.diagnostics: list[dict[str, Any]] = []
        self.pre_learn: dict[str, Any] = {}
        self.saved: list[dict[str, Any]] = []
        self.model = None
        self._restore: list[tuple[Any, str, bool, Any]] = []

    def _remember(self, obj, name: str, replacement) -> None:
        was = name in obj.__dict__
        previous = obj.__dict__.get(name)
        setattr(obj, name, replacement)
        self._restore.append((obj, name, was, previous))

    def restore(self) -> None:
        for obj, name, was, previous in reversed(self._restore):
            if was:
                setattr(obj, name, previous)
            else:
                obj.__dict__.pop(name, None)
        self._restore.clear()

    def learn(self, model, total: int, callback) -> None:
        if total != HORIZON or callback is not self.callback:
            raise RuntimeError("the runner did not pass the declared horizon and callback")
        self.model = model
        output = callback.config.output_dir
        effective = read_json(output / "effective_config.json")
        defaults = PPOHyperparams().to_dict()
        hyper = effective["hyperparams"]
        changed = [key for key, value in hyper.items() if value != defaults[key]]
        self.pre_learn = {
            "status": read_json(output / "trial_status.json")["status"],
            "declared_horizon": effective["declared_horizon"],
            "learn_calls": read_json(output / "config.json")["learn_calls"],
            "reset_num_timesteps": read_json(output / "config.json")["reset_num_timesteps"],
            "learning_rate": hyper["learning_rate"],
            "ent_coef": hyper["ent_coef"],
            "changed_from_defaults": changed,
            "observation_shape": effective["observation_shape"],
            "gamma_built": effective["gamma_built"],
            "n_envs_built": effective["n_envs_built"],
            "device": effective["device"],
            "model_zip_before_learn": (output / "model.zip").exists(),
        }
        self._wrap(model)
        try:
            execute_learn(model, total, callback)
            self.counts["n_updates_after_learn"] = int(model._n_updates)
            self.counts["num_timesteps_after_learn"] = int(model.num_timesteps)
            self.counts["total_timesteps_attribute"] = int(model._total_timesteps)
        finally:
            self.restore()

    def _wrap(self, model) -> None:
        original_learn = model.learn
        probe = self

        def wrapped_learn(*args, **kwargs):
            probe.counts["learn_calls"] += 1
            probe.counts["learn_kwargs"].append(
                {
                    "total_timesteps": kwargs.get("total_timesteps"),
                    "reset_num_timesteps": kwargs.get("reset_num_timesteps"),
                }
            )
            return original_learn(*args, **kwargs)

        self._remember(model, "learn", wrapped_learn)
        original_collect = self.callback._original_collect

        def counted_collect(*args, **kwargs):
            probe.counts["real_rollouts"] += 1
            return original_collect(*args, **kwargs)

        self.callback._original_collect = counted_collect
        original_train = self.callback._original_train

        def counted_train(*args, **kwargs):
            probe.counts["train_calls"] += 1
            return original_train(*args, **kwargs)

        self.callback._original_train = counted_train
        optimizer = model.policy.optimizer
        original_step = optimizer.step

        def counted_step(*args, **kwargs):
            probe.counts["optimizer_steps"] += 1
            return original_step(*args, **kwargs)

        self._remember(optimizer, "step", counted_step)
        original_eval = self.callback.evaluate

        def wrapped_eval(eval_model, env, **kwargs):
            training = _logged(eval_model)
            metrics = original_eval(eval_model, env, **kwargs)
            steps = int(eval_model.num_timesteps)
            episodes, collector, sunday, seed, scenario_name = _rollout(
                eval_model, probe.callback.config.trial_id
            )
            if int(eval_model.num_timesteps) != steps:
                raise RuntimeError("validation rollout changed num_timesteps")
            mean_spoiled = float(episodes["total_spoiled"].mean())
            already = {item["milestone"] for item in probe.saved}
            due = sorted(
                milestone
                for milestone in SAVE_MILESTONES
                if steps >= milestone and milestone not in already
            )
            for milestone in due:
                path = (
                    probe.callback.config.output_dir
                    / "checkpoints"
                    / f"model_step_{steps:06d}.zip"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                parameters = _parameters(eval_model)
                _save_clean(eval_model, path)
                episodes.to_csv(
                    probe.callback.config.output_dir / f"episodes_step_{steps:06d}.csv",
                    index=False,
                )
                probe.saved.append(
                    {
                        "milestone": milestone,
                        "actual_timesteps": steps,
                        "path": str(path),
                        "parameters": parameters,
                        "actions": list(collector.actions),
                        "n_episodes": int(episodes["episode"].nunique()),
                        "scenario_seed": seed,
                        "scenario_name": scenario_name,
                        "mean_spoiled": mean_spoiled,
                        "sunday_by_week": sunday,
                        "selling": _selling_report(collector, mean_spoiled)
                        if milestone == 200_000
                        else None,
                    }
                )
            row = {
                "actual_timesteps": steps,
                "declared_horizon": int(eval_model._total_timesteps),
                "gradient_epochs": int(eval_model._n_updates),
                "optimizer_steps": probe.counts["optimizer_steps"],
                "training": training,
                "n_episodes": metrics["n_episodes"],
                "scenario_seed": metrics["scenario_seed"],
                "sunday_by_week": sunday,
                "scenario_name": scenario_name,
            }
            probe.diagnostics.append(row)
            print(
                f"  checkpoint steps={steps} wealth={metrics['mean']:.1f} "
                f"median={metrics['median']:.1f} losing={metrics['losing_share']:.3f} "
                f"cvar={metrics['cvar5']:.1f} spoiled={metrics['mean_spoiled']:.2f}",
                flush=True,
            )
            return metrics

        self.callback.evaluate = wrapped_eval


def _load_matches(saved: dict[str, Any]) -> dict[str, Any]:
    from stable_baselines3 import PPO

    loaded = PPO.load(saved["path"], env=make_train_env("L2"), device="cpu")
    loaded_state = _parameters(loaded)
    parameters_match = saved["parameters"].keys() == loaded_state.keys() and all(
        torch.equal(saved["parameters"][key], loaded_state[key]) for key in saved["parameters"]
    )
    _episodes, collector, _sunday, _seed, _name = _rollout(loaded, "loaded")
    loaded_actions = collector.actions
    return {
        "path": saved["path"],
        "actual_timesteps": saved["actual_timesteps"],
        "loaded_num_timesteps": int(loaded.num_timesteps),
        "timesteps_match": int(loaded.num_timesteps) == saved["actual_timesteps"],
        "parameters_match": parameters_match,
        "validation_actions_match": loaded_actions == saved["actions"],
        "n_validation_actions": len(saved["actions"]),
        "predict_attached_on_loaded_model": "predict" in loaded.__dict__,
    }


def _curve(output: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((output / "checkpoints").glob("*.json")):
        payload = read_json(path)
        metrics = payload["metrics"]
        rows.append(
            {
                "milestone": payload["milestone"],
                "actual_timesteps": payload["actual_timesteps"],
                "checkpoint_timing": payload["checkpoint_timing"],
                "gradient_update_applied": payload["gradient_update_applied"],
                "declared_horizon": payload["declared_horizon"],
                "n_episodes": metrics["n_episodes"],
                "scenario_seed": metrics["scenario_seed"],
                "mean_terminal_wealth": metrics["mean"],
                "median_terminal_wealth": metrics["median"],
                "sd_terminal_wealth": metrics["sd"],
                "mean_trading_profit": metrics["mean_trading_profit"],
                "losing_episode_share": metrics["losing_share"],
                "cvar5_terminal_wealth": metrics["cvar5"],
                "purchase_frequency": metrics["purchase_frequency"],
                "purchase_fraction": metrics["purchase_fraction"],
                "mean_spoiled": metrics["mean_spoiled"],
                "sunday_actions": metrics["diagnostics"]["sunday_actions"],
                "mean_sunday_probabilities": metrics["diagnostics"]["mean_sunday_probabilities"],
            }
        )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check(report: dict[str, Any], learning_rate: float) -> None:
    pre = report["pre_learn"]
    counts = report["counts"]
    _require(math.isclose(pre["learning_rate"], learning_rate), "saved learning rate differs")
    _require(math.isclose(pre["ent_coef"], 0.05), "saved entropy coefficient differs")
    _require(
        set(pre["changed_from_defaults"]) == {"ent_coef", "learning_rate"},
        "unexpected hyperparameter changes",
    )
    _require(pre["status"] == "running", "configuration was not saved before learn")
    _require(pre["declared_horizon"] == HORIZON, "declared horizon changed")
    _require(pre["learn_calls"] == 1 and pre["reset_num_timesteps"] is True, "learn contract changed")
    _require(pre["observation_shape"] == [18], "observation was not the L2 min vector")
    _require(pre["gamma_built"] == 1.0 and pre["n_envs_built"] == 1 and pre["device"] == "cpu", "runtime setup changed")
    _require(pre["model_zip_before_learn"] is False, "a model existed before training")
    _require(counts["learn_calls"] == 1, "more than one learn call ran")
    _require(
        counts["learn_kwargs"] == [{"total_timesteps": HORIZON, "reset_num_timesteps": True}],
        "learn arguments differed from one full-horizon call",
    )
    _require(counts["total_timesteps_attribute"] == HORIZON, "the schedule horizon changed")
    _require(report["actual_timesteps"] == 200064, f"actual steps were {report['actual_timesteps']}")
    _require(counts["real_rollouts"] == 1563 and counts["train_calls"] == 1563, "rollout count changed")
    _require(counts["n_updates_after_learn"] == 15630, "gradient epochs changed")
    _require(counts["optimizer_steps"] == 31260, "optimizer step count changed")
    _require(report["status"] == "completed" and report["pruned_at_milestone"] is None, "trial did not complete")
    _require([row["milestone"] for row in report["curve"]] == MILESTONES, "checkpoint milestones differed")
    _require(all(row["n_episodes"] == 100 and row["scenario_seed"] == 200004 for row in report["curve"]), "validation slice changed")
    _require(all(row["gradient_update_applied"] is True for row in report["curve"]), "a checkpoint preceded its update")
    _require([item["milestone"] for item in report["saved_models"]] == [100000, 150000, 200000], "model checkpoints were not kept")
    for item in report["save_load"]:
        _require(item["timesteps_match"] and item["parameters_match"], f"save-load mismatch for {item['path']}")
        _require(item["validation_actions_match"], f"loaded actions differ for {item['path']}")
        _require(item["n_validation_actions"] == 5200, "validation rollout length changed")
        _require(item["predict_attached_on_loaded_model"] is False, "loaded model has a shadowed predict")


def _run_trial(name: str, learning_rate: float) -> dict[str, Any]:
    config = _config(name, learning_rate)
    holder: dict[str, _Probe] = {}

    def learn(model, total, callback):
        probe = _Probe(callback)
        holder["probe"] = probe
        probe.learn(model, total, callback)

    started = time.perf_counter()
    summary = TrialRunner(config).run(learn=learn)
    wall = time.perf_counter() - started
    probe = holder["probe"]
    final = probe.saved[-1]
    episode_path = config.output_dir / f"episodes_step_{final['actual_timesteps']:06d}.csv"
    final_episodes = pd.read_csv(episode_path)
    final_episodes.to_csv(config.output_dir / "episodes_final.csv", index=False)
    save_load = [_load_matches(item) for item in probe.saved]
    from stable_baselines3 import PPO

    final_loaded = PPO.load(config.output_dir / "model.zip", env=make_train_env("L2"), device="cpu")
    final_parameters = _parameters(probe.model)
    loaded_parameters = _parameters(final_loaded)
    save_load.append(
        {
            "path": str(config.output_dir / "model.zip"),
            "actual_timesteps": int(probe.model.num_timesteps),
            "loaded_num_timesteps": int(final_loaded.num_timesteps),
            "timesteps_match": int(final_loaded.num_timesteps) == int(probe.model.num_timesteps),
            "parameters_match": final_parameters.keys() == loaded_parameters.keys()
            and all(
                torch.equal(final_parameters[key], loaded_parameters[key]) for key in final_parameters
            ),
            "validation_actions_match": _rollout(final_loaded, "final-loaded")[1].actions == final["actions"],
            "n_validation_actions": len(final["actions"]),
            "predict_attached_on_loaded_model": "predict" in final_loaded.__dict__,
        }
    )
    report = {
        "trial": name,
        "learning_rate": learning_rate,
        "ent_coef": 0.05,
        "wall_seconds": wall,
        "runner_runtime_seconds": summary["runtime_seconds"],
        "runner_eval_seconds": summary["eval_seconds"],
        "status": read_json(config.output_dir / "trial_status.json")["status"],
        "actual_timesteps": summary["actual_timesteps"],
        "pruned_at_milestone": summary["pruned_at_milestone"],
        "pre_learn": probe.pre_learn,
        "counts": probe.counts,
        "checkpoint_training": probe.diagnostics,
        "curve": _curve(config.output_dir),
        "saved_models": [
            {
                "milestone": item["milestone"],
                "actual_timesteps": item["actual_timesteps"],
                "path": item["path"],
                "n_episodes": item["n_episodes"],
                "scenario_seed": item["scenario_seed"],
            }
            for item in probe.saved
        ],
        "sunday_by_week": final["sunday_by_week"],
        "selling": final["selling"],
        "save_load": save_load,
    }
    write_json(config.output_dir / "experiment_report.json", report)
    _check(report, learning_rate)
    return report


def _policy_frame(policy: str) -> pd.DataFrame:
    if policy == "ppo":
        frame = pd.read_csv(BASELINE_EPISODES)
    elif policy == "ppo_ent005_lr3e-4":
        frame = pd.read_csv(REFERENCE_DIR / "episodes_final.csv")
    else:
        unified = pd.read_csv(UNIFIED_EPISODES)
        frame = unified.loc[unified["policy"] == policy].copy()
    frame["episode"] = frame["episode"].astype(int)
    return frame


def _reference_selling() -> dict[str, Any]:
    from stable_baselines3 import PPO

    model = PPO.load(REFERENCE_DIR / "model.zip", env=make_train_env("L2"), device="cpu")
    episodes, collector, sunday, seed, name = _rollout(model, "ent005-lr3e-4")
    return {
        "source_model": str(REFERENCE_DIR / "model.zip"),
        "retrained": False,
        "scenario_seed": seed,
        "scenario_name": name,
        "n_episodes": int(episodes["episode"].nunique()),
        "mean_terminal_wealth": float(episodes["terminal_wealth"].mean()),
        "selling": _selling_report(collector, float(episodes["total_spoiled"].mean())),
        "sunday_by_week": sunday,
    }


def _comparisons(reports: list[dict[str, Any]]) -> dict[str, Any]:
    frames = {policy: _policy_frame(policy) for policy in (*COMPARISON_POLICIES, "ppo_ent005_lr3e-4")}
    expected = list(range(N_EVAL))
    for policy, frame in frames.items():
        if sorted(frame["episode"].tolist()) != expected:
            raise RuntimeError(f"{policy} episodes are not validation episodes 0-99")
    reference_mean = float(frames["ppo_ent005_lr3e-4"]["terminal_wealth"].mean())
    if not math.isclose(reference_mean, 497155.10, rel_tol=0, abs_tol=0.05):
        raise RuntimeError(f"reference mean wealth was {reference_mean}")
    rows = []
    for report in reports:
        episodes = pd.read_csv(ROOT / report["trial"] / "episodes_final.csv")
        episodes["episode"] = episodes["episode"].astype(int)
        if sorted(episodes["episode"].tolist()) != expected:
            raise RuntimeError(f"{report['trial']} episodes are not 0-99")
        paired = {}
        for policy in ("ppo_ent005_lr3e-4", "threshold"):
            paired[policy] = paired_episode_difference(
                episodes,
                frames[policy],
                column="terminal_wealth",
                n_boot=2000,
                seed=200004,
            )
            paired[policy]["interpretation"] = (
                "scenario-level variation for these two fixed policies; "
                "not uncertainty across training seeds"
            )
        rows.append(
            {
                "trial": report["trial"],
                "learning_rate": report["learning_rate"],
                "mean_terminal_wealth": float(episodes["terminal_wealth"].mean()),
                "reference_means": {
                    policy: float(frame["terminal_wealth"].mean()) for policy, frame in frames.items()
                },
                "paired_terminal_wealth": paired,
            }
        )
    return {
        "validation": "validation_L2_4w episodes 0-99, scenario seed 200004",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 200004,
        "reference_retrained": False,
        "trials": rows,
    }


def _preflight() -> None:
    defaults = PPOHyperparams().to_dict()
    reference = pd.read_csv(REFERENCE_DIR / "episodes_final.csv")
    reference["episode"] = reference["episode"].astype(int)
    if sorted(reference["episode"].tolist()) != list(range(N_EVAL)):
        raise SystemExit("reference episodes are not validation episodes 0-99")
    mean = float(reference["terminal_wealth"].mean())
    if not math.isclose(mean, 497155.10, rel_tol=0, abs_tol=0.05):
        raise SystemExit(f"reference mean wealth was {mean}")
    for _name, rate in TRIALS:
        merged = effective_hyperparams("ppo", {"learning_rate": rate, "ent_coef": 0.05})
        roundtrip = json.loads(json.dumps(merged))
        changed = [key for key, value in roundtrip.items() if value != defaults[key]]
        if set(changed) != {"ent_coef", "learning_rate"}:
            raise SystemExit(f"unexpected hyperparameter changes for {rate}: {changed}")
        if not math.isclose(roundtrip["learning_rate"], rate):
            raise SystemExit(f"learning rate {rate} did not survive JSON")
        if not math.isclose(roundtrip["ent_coef"], 0.05):
            raise SystemExit("entropy coefficient did not survive JSON")


def main() -> None:
    if any((ROOT / name).exists() for name, _rate in TRIALS):
        raise SystemExit("a learning-rate trial directory already exists")
    if not (REFERENCE_DIR / "model.zip").exists():
        raise SystemExit("the ent_coef 0.05 reference model is missing")
    _preflight()
    print("scoring saved learning_rate=0.0003 selling behavior", flush=True)
    reference = _reference_selling()
    write_json(ROOT / "reference_lr3e-4_selling.json", reference)
    finished = []
    try:
        for name, learning_rate in TRIALS:
            print(f"starting {name} learning_rate={learning_rate}", flush=True)
            finished.append(_run_trial(name, learning_rate))
            print(
                f"finished {name} steps={finished[-1]['actual_timesteps']} "
                f"wall={finished[-1]['wall_seconds']:.1f}s",
                flush=True,
            )
        write_json(ROOT / "paired_comparisons.json", _comparisons(finished))
    except Exception:
        write_json(
            ROOT / "experiment_failure.json",
            {"finished": [row["trial"] for row in finished], "traceback": traceback.format_exc()},
        )
        raise
    write_json(
        ROOT / "experiment_summary.json",
        {
            "requested_timesteps_per_trial": HORIZON,
            "ent_coef": 0.05,
            "n_validation_episodes_every_checkpoint": N_EVAL,
            "reference_model": str(REFERENCE_DIR / "model.zip"),
            "reference_retrained": False,
            "trials": [
                {
                    "trial": row["trial"],
                    "learning_rate": row["learning_rate"],
                    "actual_timesteps": row["actual_timesteps"],
                    "gradient_epochs": row["counts"]["n_updates_after_learn"],
                    "optimizer_steps": row["counts"]["optimizer_steps"],
                    "wall_seconds": row["wall_seconds"],
                    "eval_seconds": row["runner_eval_seconds"],
                    "final_mean_terminal_wealth": row["curve"][-1]["mean_terminal_wealth"],
                    "final_median_terminal_wealth": row["curve"][-1]["median_terminal_wealth"],
                    "final_losing_share": row["curve"][-1]["losing_episode_share"],
                    "final_cvar5": row["curve"][-1]["cvar5_terminal_wealth"],
                    "final_mean_spoiled": row["curve"][-1]["mean_spoiled"],
                }
                for row in finished
            ],
        },
    )


if __name__ == "__main__":
    main()
