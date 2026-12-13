"""Three direct L2 PPO trials that change only the entropy coefficient.

Every checkpoint scores validation episodes 0-99. The runner has one validation
size, so intermediate and final evaluations use that same 100-episode slice.
Returns are experiment diagnostics for seed 42, not a selected configuration.
"""

from __future__ import annotations

import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from turnip.agents.hyperparams import PPOHyperparams
from turnip.agents.ppo import PPOPolicy, TRAIN_METRIC_KEYS, action_probabilities, make_train_env
from turnip.agents.trial_config import TrialConfig, read_json, validation_slice, write_json
from turnip.agents.trial_eval import evaluate_validation
from turnip.agents.trial_runner import TrialRunner, execute_learn
from turnip.metrics import aggregate_episodes, paired_episode_difference
from turnip.rollout import run_policy

ROOT = Path(__file__).resolve().parent
HORIZON = 200_000
MILESTONES = [25_000, 50_000, 100_000, 150_000, 200_000]
N_EVAL = 100
TRIALS = (
    ("ent-0p01", 0.01),
    ("ent-0p05", 0.05),
    ("ent-0p10", 0.1),
)
BASELINE_EPISODES = Path(
    "results/eval/l2_ppo_direct_200k_validation_100ep_20261212/episodes_final.csv"
)
BASELINE_TRAINING = Path(
    "results/eval/l2_ppo_direct_200k_validation_100ep_20261212/training_diagnostics.json"
)
UNIFIED_EPISODES = Path(
    "results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_episodes.csv"
)
COMPARISON_POLICIES = ("ppo", "threshold", "dqn", "ppo_recurrent", "bayesian_a")


def _config(name: str, ent_coef: float) -> TrialConfig:
    return TrialConfig(
        algorithm="ppo",
        level="L2",
        seed=42,
        hyperparams={"ent_coef": ent_coef},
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
        if key in values:
            payload[key] = float(values[key])
        else:
            payload[key] = None
    entropy_loss = payload.get("train/entropy_loss")
    payload["entropy"] = None if entropy_loss is None else float(-entropy_loss)
    return payload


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
        config = read_json(output / "config.json")
        effective = read_json(output / "effective_config.json")
        defaults = PPOHyperparams().to_dict()
        changed = [
            key
            for key, value in effective["hyperparams"].items()
            if key != "ent_coef" and value != defaults[key]
        ]
        self.pre_learn = {
            "status": read_json(output / "trial_status.json")["status"],
            "declared_horizon": effective["declared_horizon"],
            "learn_calls": config["learn_calls"],
            "reset_num_timesteps": config["reset_num_timesteps"],
            "ent_coef": effective["hyperparams"]["ent_coef"],
            "unchanged_hyperparameters": changed,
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

        def wrapped_eval(model, env, **kwargs):
            training = _logged(model)
            metrics = original_eval(model, env, **kwargs)
            row = {
                "actual_timesteps": int(model.num_timesteps),
                "declared_horizon": int(model._total_timesteps),
                "gradient_epochs": int(model._n_updates),
                "optimizer_steps": probe.counts["optimizer_steps"],
                "train_calls": probe.counts["train_calls"],
                "training": training,
                "n_episodes": metrics["n_episodes"],
                "scenario_seed": metrics["scenario_seed"],
                "episode_ids_first_last": [metrics["episode_ids"][0], metrics["episode_ids"][-1]],
            }
            probe.diagnostics.append(row)
            print(
                f"  checkpoint steps={row['actual_timesteps']} "
                f"wealth={metrics['mean']:.1f} "
                f"purchase_frequency={metrics['purchase_frequency']:.3f}",
                flush=True,
            )
            return metrics

        self.callback.evaluate = wrapped_eval


class _SundayPolicy:
    def __init__(self, model, sundays: list[dict[str, Any]], actions: list[int]) -> None:
        self.policy = PPOPolicy(model)
        self.sundays = sundays
        self.actions = actions

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        action = int(self.policy.act(obs, info))
        self.actions.append(action)
        state = info.get("state")
        if isinstance(state, dict) and int(state.get("phase", -1)) == 0:
            self.sundays.append(
                {
                    "week_index": int(state["week_index"]),
                    "action": action,
                    "observation": np.array(obs, copy=True),
                }
            )
        return action


def _rollout(model, name: str):
    env = make_train_env("L2")
    scenario = validation_slice("L2", N_EVAL, 0)
    sundays: list[dict[str, Any]] = []
    actions: list[int] = []

    def factory():
        return _SundayPolicy(model, sundays, actions)

    frame = run_policy(env, factory, scenario, policy_name=name)
    episodes = aggregate_episodes(frame, n_weeks=4)
    return episodes, sundays, actions, int(scenario.seed), scenario.name


def _sunday_by_week(model, sundays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for week in range(4):
        chosen = [row for row in sundays if row["week_index"] == week]
        counts = np.bincount([row["action"] for row in chosen], minlength=5)
        observations = np.stack([row["observation"] for row in chosen])
        probabilities = action_probabilities(model, observations).mean(axis=0)
        rows.append(
            {
                "week_index": week,
                "n_sundays": int(len(chosen)),
                "action_counts": [int(count) for count in counts[:5]],
                "mean_action_probabilities": [float(value) for value in probabilities],
            }
        )
    return rows


def _save_load(model, path: Path, live_actions: list[int]) -> dict[str, Any]:
    from stable_baselines3 import PPO

    loaded = PPO.load(path, env=make_train_env("L2"), device="cpu")
    _episodes, _sundays, loaded_actions, _seed, _name = _rollout(loaded, "loaded")
    live_state = {key: tensor.detach().cpu() for key, tensor in model.policy.state_dict().items()}
    loaded_state = {
        key: tensor.detach().cpu() for key, tensor in loaded.policy.state_dict().items()
    }
    parameters_match = live_state.keys() == loaded_state.keys() and all(
        torch.equal(live_state[key], loaded_state[key]) for key in live_state
    )
    return {
        "live_num_timesteps": int(model.num_timesteps),
        "loaded_num_timesteps": int(loaded.num_timesteps),
        "timesteps_match": int(model.num_timesteps) == int(loaded.num_timesteps),
        "parameters_match": parameters_match,
        "validation_actions_match": live_actions == loaded_actions,
        "n_validation_actions": len(live_actions),
        "predict_attached_on_loaded_model": "predict" in loaded.__dict__,
    }


def _curve(output: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((output / "checkpoints").glob("*.json")):
        payload = read_json(path)
        metrics = payload["metrics"]
        diagnostics = metrics["diagnostics"]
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
                "sunday_actions": diagnostics["sunday_actions"],
                "mean_sunday_probabilities": diagnostics["mean_sunday_probabilities"],
            }
        )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check(report: dict[str, Any]) -> None:
    pre = report["pre_learn"]
    counts = report["counts"]
    _require(math.isclose(pre["ent_coef"], report["ent_coef"]), "saved entropy coefficient differs")
    _require(pre["status"] == "running", "configuration was not saved before learn")
    _require(pre["declared_horizon"] == HORIZON, "declared horizon changed")
    _require(pre["learn_calls"] == 1 and pre["reset_num_timesteps"] is True, "learn contract changed")
    _require(pre["unchanged_hyperparameters"] == [], f"unexpected hyperparameter changes: {pre['unchanged_hyperparameters']}")
    _require(pre["observation_shape"] == [18], "observation was not the L2 min vector")
    _require(pre["gamma_built"] == 1.0 and pre["n_envs_built"] == 1 and pre["device"] == "cpu", "runtime setup changed")
    _require(pre["model_zip_before_learn"] is False, "a model existed before training")
    _require(counts["learn_calls"] == 1, "more than one learn call ran")
    _require(
        counts["learn_kwargs"] == [{"total_timesteps": HORIZON, "reset_num_timesteps": True}],
        "learn arguments differed from one full-horizon call",
    )
    _require(counts["total_timesteps_attribute"] == HORIZON, "the schedule horizon changed during training")
    _require(report["actual_timesteps"] == 200064, f"actual steps were {report['actual_timesteps']}")
    _require(counts["real_rollouts"] == 1563, f"rollouts were {counts['real_rollouts']}")
    _require(counts["train_calls"] == 1563, f"train calls were {counts['train_calls']}")
    _require(counts["n_updates_after_learn"] == 15630, f"gradient epochs were {counts['n_updates_after_learn']}")
    _require(counts["optimizer_steps"] == 31260, f"optimizer steps were {counts['optimizer_steps']}")
    _require(report["status"] == "completed", f"status was {report['status']}")
    _require(report["pruned_at_milestone"] is None, "a trial was pruned")
    _require(
        [row["milestone"] for row in report["curve"]] == MILESTONES,
        "checkpoint milestones differed",
    )
    _require(all(row["n_episodes"] == N_EVAL for row in report["curve"]), "a checkpoint did not score 100 episodes")
    _require(all(row["scenario_seed"] == 200004 for row in report["curve"]), "a checkpoint left the validation seed")
    _require(all(row["gradient_update_applied"] is True for row in report["curve"]), "a checkpoint preceded its update")
    save = report["save_load"]
    _require(save["timesteps_match"] and save["parameters_match"], "save-load parameters or steps differ")
    _require(save["validation_actions_match"], "loaded actions differ")
    _require(save["n_validation_actions"] == N_EVAL * 52, "the validation rollout length changed")
    _require(save["predict_attached_on_loaded_model"] is False, "loaded model has a shadowed predict")


def _run_trial(name: str, ent_coef: float) -> dict[str, Any]:
    config = _config(name, ent_coef)
    holder: dict[str, _Probe] = {}

    def learn(model, total, callback):
        probe = _Probe(callback)
        holder["probe"] = probe
        probe.learn(model, total, callback)

    started = time.perf_counter()
    summary = TrialRunner(config).run(learn=learn)
    wall = time.perf_counter() - started
    probe = holder["probe"]
    episodes, sundays, actions, seed, scenario_name = _rollout(probe.model, name)
    episodes.to_csv(config.output_dir / "episodes_final.csv", index=False)
    by_week = _sunday_by_week(probe.model, sundays)
    save_load = _save_load(probe.model, config.output_dir / "model.zip", actions)
    report = {
        "trial": name,
        "ent_coef": ent_coef,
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
        "final_scenario_seed": seed,
        "final_scenario_name": scenario_name,
        "final_n_episodes": int(episodes["episode"].nunique()),
        "sunday_by_week": by_week,
        "save_load": save_load,
    }
    write_json(config.output_dir / "experiment_report.json", report)
    _check(report)
    return report


def _baseline_frame(policy: str) -> pd.DataFrame:
    if policy == "ppo":
        frame = pd.read_csv(BASELINE_EPISODES)
    else:
        unified = pd.read_csv(UNIFIED_EPISODES)
        frame = unified.loc[unified["policy"] == policy].copy()
    frame["episode"] = frame["episode"].astype(int)
    return frame


def _comparisons(reports: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_training = read_json(BASELINE_TRAINING)
    baselines = {policy: _baseline_frame(policy) for policy in COMPARISON_POLICIES}
    expected = list(range(N_EVAL))
    for policy, frame in baselines.items():
        if sorted(frame["episode"].tolist()) != expected:
            raise RuntimeError(f"{policy} episodes are not validation episodes 0-99")
    if int(baseline_training["actual_timesteps"]) != 200064:
        raise RuntimeError("the saved baseline step count is not 200064")
    if float(baselines["ppo"]["terminal_wealth"].mean()) != 115000.0:
        raise RuntimeError("the saved baseline mean wealth is not 115000")
    rows = []
    for report in reports:
        episodes = pd.read_csv(ROOT / report["trial"] / "episodes_final.csv")
        if sorted(episodes["episode"].astype(int).tolist()) != expected:
            raise RuntimeError(f"{report['trial']} final episodes are not 0-99")
        paired = {}
        for policy in ("ppo", "threshold"):
            paired[policy] = paired_episode_difference(
                episodes,
                baselines[policy],
                column="terminal_wealth",
                n_boot=2000,
                seed=200004,
            )
            paired[policy]["interpretation"] = (
                "scenario-level variation for these two fixed policies; "
                "not uncertainty across training seeds"
            )
        means = {
            policy: float(baselines[policy]["terminal_wealth"].mean())
            for policy in COMPARISON_POLICIES
        }
        rows.append(
            {
                "trial": report["trial"],
                "ent_coef": report["ent_coef"],
                "mean_terminal_wealth": float(episodes["terminal_wealth"].mean()),
                "reference_means": means,
                "paired_terminal_wealth": paired,
            }
        )
    return {
        "baseline_actual_timesteps": int(baseline_training["actual_timesteps"]),
        "baseline_retrained": False,
        "validation": "validation_L2_4w episodes 0-99, scenario seed 200004",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 200004,
        "trials": rows,
    }


def main() -> None:
    if any((ROOT / name).exists() for name, _coef in TRIALS):
        raise SystemExit("an entropy trial directory already exists")
    finished = []
    try:
        for name, ent_coef in TRIALS:
            print(f"starting {name} ent_coef={ent_coef}", flush=True)
            finished.append(_run_trial(name, ent_coef))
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
            "n_validation_episodes_every_checkpoint": N_EVAL,
            "validation_note": (
                "The runner scores the same validation count at every milestone. "
                "All checkpoints use episodes 0-99, so the curve is not a 20-episode estimate."
            ),
            "trials": [
                {
                    "trial": row["trial"],
                    "ent_coef": row["ent_coef"],
                    "actual_timesteps": row["actual_timesteps"],
                    "gradient_epochs": row["counts"]["n_updates_after_learn"],
                    "optimizer_steps": row["counts"]["optimizer_steps"],
                    "wall_seconds": row["wall_seconds"],
                    "eval_seconds": row["runner_eval_seconds"],
                    "final_mean_terminal_wealth": row["curve"][-1]["mean_terminal_wealth"],
                    "final_purchase_frequency": row["curve"][-1]["purchase_frequency"],
                }
                for row in finished
            ],
        },
    )


if __name__ == "__main__":
    main()
