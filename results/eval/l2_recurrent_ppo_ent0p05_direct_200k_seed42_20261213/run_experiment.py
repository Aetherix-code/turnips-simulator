"""One direct L2 Recurrent PPO trial. The only change from the historical baseline is ent_coef 0.05.

Checkpoints are scored after completed rollout updates. Recurrent state resets
between episodes and continues across weeks. The ent_coef 0 reference is not retrained.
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

from turnip.agents.hyperparams import RecurrentPPOHyperparams
from turnip.agents.ppo import TRAIN_METRIC_KEYS, make_train_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    save_recurrent_ppo,
)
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
TRIAL = ("ent-0p05", 0.05)
REFERENCE_EPISODES = Path(
    "results/eval/l2_recurrent_ppo_direct_200k_validation_100ep_20261212/episodes_final.csv"
)
UNIFIED_EPISODES = Path(
    "results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_episodes.csv"
)
TUNED_PPO_EPISODES = Path(
    "results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05/episodes_final.csv"
)
TUNED_DQN_EPISODES = Path(
    "results/eval/l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/lr-3e-4/episodes_final.csv"
)
COMPARISON_POLICIES = (
    "ppo_recurrent",
    "threshold",
    "bayesian_a",
    "tuned_dqn",
    "tuned_ppo",
)
PAIRED_POLICIES = ("ppo_recurrent", "threshold")
REFERENCE_MEANS = {
    "ppo_recurrent": 461_622.41,
    "threshold": 398_522.77,
    "bayesian_a": 1_296_762.04,
    "tuned_dqn": 758_405.13,
    "tuned_ppo": 497_155.10,
}


def _config() -> TrialConfig:
    name, ent_coef = TRIAL
    return TrialConfig(
        algorithm="ppo_recurrent",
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
        payload[key] = float(values[key]) if key in values else None
    entropy_loss = payload.get("train/entropy_loss")
    payload["entropy"] = None if entropy_loss is None else float(-entropy_loss)
    return payload


def _save_clean(model, path: Path) -> None:
    """Save with the recurrent helper and without temporary training wrappers."""
    hidden = {
        name: model.__dict__.pop(name)
        for name in ("learn", "train", "collect_rollouts", "predict")
        if name in model.__dict__
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert_predict_integrity(model)
        save_recurrent_ppo(model, path)
        assert_predict_integrity(model)
    finally:
        model.__dict__.update(hidden)


def _parameters(model) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.policy.state_dict().items()}


def _states_equal(left, right) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.shape == right.shape and torch.equal(left.detach().cpu(), right.detach().cpu())
    if isinstance(left, tuple) and isinstance(right, tuple) and len(left) == len(right):
        return all(_states_equal(item, other) for item, other in zip(left, right, strict=True))
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.shape == right.shape and np.array_equal(left, right)
    return left is right


def _started(row: dict[str, Any]) -> bool:
    return bool(np.asarray(row["episode_start"]).reshape(-1)[0])


def _state_report(episodes: list[list[dict[str, Any]]]) -> dict[str, Any]:
    lengths = [len(episode) for episode in episodes]
    first_only = all(
        _started(episode[0]) and not any(_started(step) for step in episode[1:])
        for episode in episodes
    )
    weeks_continue = all(
        not _started(episode[index]) for episode in episodes for index in (13, 26, 39)
    )
    carried = all(
        _states_equal(episode[index]["out_state"], episode[index + 1]["in_state"])
        for episode in episodes
        for index in range(len(episode) - 1)
    )
    reset = all(episode[0]["in_state"] is None for episode in episodes)
    return {
        "n_episodes": len(episodes),
        "steps_per_episode": lengths,
        "episode_start_only_on_first_step": first_only,
        "state_reset_between_episodes": reset,
        "state_carried_within_episode": carried,
        "week_boundaries_continue_state": weeks_continue,
    }


class _Collector:
    def __init__(self) -> None:
        self.actions: list[int] = []
        self.sundays: list[dict[str, Any]] = []
        self.episodes: list[list[dict[str, Any]]] = []


class _TracePolicy:
    def __init__(self, model, collector: _Collector) -> None:
        trace: list[dict[str, Any]] = []
        collector.episodes.append(trace)
        self.policy = RecurrentPPOPolicy(model, trace=trace)
        self.collector = collector

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        state = info.get("state") if isinstance(info, dict) else None
        action = int(self.policy.act(obs, info))
        self.collector.actions.append(action)
        if isinstance(state, dict) and int(state.get("phase", -1)) == 0:
            self.collector.sundays.append(
                {"week_index": int(state["week_index"]), "action": action}
            )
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
        return episodes

    episodes = preserve_training_state(model, run)
    return episodes, collector, int(scenario.seed), scenario.name


def _sunday_counts(sundays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for week in range(4):
        chosen = [row["action"] for row in sundays if row["week_index"] == week]
        counts = np.bincount(chosen, minlength=5) if chosen else np.zeros(5, dtype=int)
        rows.append(
            {
                "week_index": week,
                "n_sundays": int(len(chosen)),
                "action_counts": [int(count) for count in counts[:5]],
            }
        )
    return rows


class _Probe:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.counts = {"learn_calls": 0, "learn_kwargs": [], "real_rollouts": 0, "train_calls": 0, "optimizer_steps": 0}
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
        defaults = RecurrentPPOHyperparams().to_dict()
        hyper = effective["hyperparams"]
        changed = [key for key, value in hyper.items() if value != defaults[key]]
        actor = model.policy.lstm_actor
        critic = getattr(model.policy, "lstm_critic", None)
        self.pre_learn = {
            "status": read_json(output / "trial_status.json")["status"],
            "declared_horizon": effective["declared_horizon"],
            "learn_calls": read_json(output / "config.json")["learn_calls"],
            "reset_num_timesteps": read_json(output / "config.json")["reset_num_timesteps"],
            "ent_coef": hyper["ent_coef"],
            "learning_rate": hyper["learning_rate"],
            "changed_from_defaults": changed,
            "observation_shape": effective["observation_shape"],
            "gamma_built": effective["gamma_built"],
            "n_envs_built": effective["n_envs_built"],
            "device": effective["device"],
            "model_class": effective["model_class"],
            "model_zip_before_learn": (output / "model.zip").exists(),
            "lstm_hidden_size": hyper["lstm_hidden_size"],
            "lstm_actor_hidden": int(actor.hidden_size),
            "lstm_critic_hidden": None if critic is None else int(critic.hidden_size),
            "n_lstm_layers": int(actor.num_layers),
            "shared_lstm": hyper["shared_lstm"],
            "enable_critic_lstm": hyper["enable_critic_lstm"],
            "predict_shadowed_before_learn": "predict" in model.__dict__,
        }
        assert_predict_integrity(model)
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
            steps = int(eval_model.num_timesteps)
            training = _logged(eval_model)
            metrics = original_eval(eval_model, env, **kwargs)
            if int(eval_model.num_timesteps) != steps:
                raise RuntimeError("validation changed num_timesteps")
            already = {item["milestone"] for item in probe.saved}
            due = sorted(
                milestone
                for milestone in SAVE_MILESTONES
                if steps >= milestone and milestone not in already
            )
            sunday = None
            state_report = None
            for milestone in due:
                path = (
                    probe.callback.config.output_dir
                    / "checkpoints"
                    / f"model_step_{steps:06d}.zip"
                )
                parameters = _parameters(eval_model)
                _save_clean(eval_model, path)
                episodes, collector, seed, _name = _rollout(eval_model, probe.callback.config.trial_id)
                rollout_mean = float(episodes["terminal_wealth"].mean())
                if not math.isclose(rollout_mean, float(metrics["mean"]), abs_tol=0.05):
                    raise RuntimeError("extra validation rollout disagreed with the checkpoint score")
                episodes.to_csv(
                    probe.callback.config.output_dir / f"episodes_step_{steps:06d}.csv",
                    index=False,
                )
                sunday = _sunday_counts(collector.sundays)
                state_report = _state_report(collector.episodes)
                probe.saved.append(
                    {
                        "milestone": milestone,
                        "actual_timesteps": steps,
                        "path": str(path),
                        "parameters": parameters,
                        "actions": list(collector.actions),
                        "n_episodes": int(episodes["episode"].nunique()),
                        "scenario_seed": seed,
                        "sunday_by_week": sunday,
                        "recurrent_state": state_report,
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
                "recurrent_state": state_report,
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


def _load_for_check(path: Path):
    """Load without hiding a pickled ``predict`` override."""
    from sb3_contrib import RecurrentPPO

    loaded = RecurrentPPO.load(path, env=make_train_env("L2"), device="cpu")
    shadowed = "predict" in loaded.__dict__
    if shadowed:
        del loaded.__dict__["predict"]
    assert_predict_integrity(loaded)
    return loaded, shadowed


def _load_matches(saved: dict[str, Any]) -> dict[str, Any]:
    loaded, shadowed = _load_for_check(Path(saved["path"]))
    loaded_state = _parameters(loaded)
    parameters_match = saved["parameters"].keys() == loaded_state.keys() and all(
        torch.equal(saved["parameters"][key], loaded_state[key]) for key in saved["parameters"]
    )
    _episodes, collector, _seed, _name = _rollout(loaded, "loaded")
    return {
        "path": saved["path"],
        "actual_timesteps": saved["actual_timesteps"],
        "loaded_num_timesteps": int(loaded.num_timesteps),
        "timesteps_match": int(loaded.num_timesteps) == saved["actual_timesteps"],
        "parameters_match": parameters_match,
        "validation_actions_match": collector.actions == saved["actions"],
        "n_validation_actions": len(saved["actions"]),
        "predict_attached_on_loaded_model": shadowed,
        "recurrent_state": _state_report(collector.episodes),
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
                "episode_start_decisions": diagnostics.get("episode_start_decisions"),
                "continued_decisions": diagnostics.get("continued_decisions"),
                "predict_uses_current_policy": diagnostics.get("predict_uses_current_policy"),
            }
        )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _state_ok(report: dict[str, Any] | None) -> bool:
    if not isinstance(report, dict):
        return False
    return (
        report["n_episodes"] == 100
        and report["steps_per_episode"] == [52] * 100
        and report["episode_start_only_on_first_step"] is True
        and report["state_reset_between_episodes"] is True
        and report["state_carried_within_episode"] is True
        and report["week_boundaries_continue_state"] is True
    )


def _check(report: dict[str, Any]) -> None:
    pre = report["pre_learn"]
    counts = report["counts"]
    _require(math.isclose(pre["ent_coef"], 0.05), "saved entropy coefficient differs")
    _require(math.isclose(pre["learning_rate"], 0.0003), "learning rate differs from the baseline")
    _require(pre["changed_from_defaults"] == ["ent_coef"], "unexpected hyperparameter changes")
    _require(pre["lstm_hidden_size"] == 64, "LSTM width differs")
    _require(pre["lstm_actor_hidden"] == 64 and pre["lstm_critic_hidden"] == 64, "built LSTM width differs")
    _require(pre["n_lstm_layers"] == 1, "LSTM depth differs")
    _require(pre["shared_lstm"] is False and pre["enable_critic_lstm"] is True, "LSTM layout differs")
    _require(pre["status"] == "running", "configuration was not saved before learn")
    _require(pre["declared_horizon"] == HORIZON, "declared horizon changed")
    _require(pre["learn_calls"] == 1 and pre["reset_num_timesteps"] is True, "learn contract changed")
    _require(pre["observation_shape"] == [18], "observation was not the L2 min vector")
    _require(pre["model_class"] == "RecurrentPPO", "model was not Recurrent PPO")
    _require(pre["gamma_built"] == 1.0 and pre["n_envs_built"] == 1 and pre["device"] == "cpu", "runtime setup changed")
    _require(pre["model_zip_before_learn"] is False, "a model existed before training")
    _require(pre["predict_shadowed_before_learn"] is False, "predict was shadowed before training")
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
    _require(
        [row["actual_timesteps"] for row in report["curve"]] == [25088, 50048, 100096, 150016, 200064],
        "a checkpoint did not follow a completed rollout",
    )
    _require(
        all(row["checkpoint_timing"] == "after_rollout_gradient_update" for row in report["curve"]),
        "a checkpoint was not scored after its rollout update",
    )
    _require(all(row["gradient_update_applied"] is True for row in report["curve"]), "a checkpoint preceded its update")
    _require(
        all(row["n_episodes"] == 100 and row["scenario_seed"] == 200004 for row in report["curve"]),
        "validation slice changed",
    )
    _require(
        all(row["episode_start_decisions"] == 100 and row["continued_decisions"] == 5100 for row in report["curve"]),
        "recurrent episode boundaries changed",
    )
    _require(
        all(row["predict_uses_current_policy"] == "predict_current_policy" for row in report["curve"]),
        "evaluation did not use the current policy predict",
    )
    _require([item["milestone"] for item in report["saved_models"]] == [100000, 150000, 200000], "model checkpoints were not kept")
    for item in report["save_load"]:
        _require(item["timesteps_match"] and item["parameters_match"], f"save-load mismatch for {item['path']}")
        _require(item["validation_actions_match"], f"loaded actions differ for {item['path']}")
        _require(item["n_validation_actions"] == 5200, "validation rollout length changed")
        _require(item["predict_attached_on_loaded_model"] is False, "loaded model has a shadowed predict")
        _require(_state_ok(item["recurrent_state"]), f"loaded recurrent state failed for {item['path']}")
    for item in report["saved_state_checks"]:
        _require(_state_ok(item), "a saved checkpoint did not preserve recurrent state")


def _run_trial() -> dict[str, Any]:
    name, ent_coef = TRIAL
    config = _config()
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
    pd.read_csv(episode_path).to_csv(config.output_dir / "episodes_final.csv", index=False)
    save_load = [_load_matches(item) for item in probe.saved]
    final_loaded, shadowed = _load_for_check(config.output_dir / "model.zip")
    final_parameters = _parameters(probe.model)
    loaded_parameters = _parameters(final_loaded)
    loaded_collector = _rollout(final_loaded, "final-loaded")[1]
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
            "validation_actions_match": loaded_collector.actions == final["actions"],
            "n_validation_actions": len(final["actions"]),
            "predict_attached_on_loaded_model": shadowed,
            "recurrent_state": _state_report(loaded_collector.episodes),
        }
    )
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
        "saved_state_checks": [item["recurrent_state"] for item in probe.saved],
        "sunday_by_week": final["sunday_by_week"],
        "save_load": save_load,
    }
    write_json(config.output_dir / "experiment_report.json", report)
    _check(report)
    return report


def _policy_frame(policy: str) -> pd.DataFrame:
    if policy == "ppo_recurrent":
        frame = pd.read_csv(REFERENCE_EPISODES)
    elif policy == "tuned_ppo":
        frame = pd.read_csv(TUNED_PPO_EPISODES)
    elif policy == "tuned_dqn":
        frame = pd.read_csv(TUNED_DQN_EPISODES)
    else:
        unified = pd.read_csv(UNIFIED_EPISODES)
        frame = unified.loc[unified["policy"] == policy].copy()
    frame["episode"] = frame["episode"].astype(int)
    return frame


def _comparisons(report: dict[str, Any]) -> dict[str, Any]:
    frames = {policy: _policy_frame(policy) for policy in COMPARISON_POLICIES}
    expected = list(range(N_EVAL))
    for policy, frame in frames.items():
        if sorted(frame["episode"].tolist()) != expected:
            raise RuntimeError(f"{policy} episodes are not validation episodes 0-99")
        mean = float(frame["terminal_wealth"].mean())
        if not math.isclose(mean, REFERENCE_MEANS[policy], rel_tol=0, abs_tol=0.05):
            raise RuntimeError(f"{policy} mean wealth was {mean}")
    episodes = pd.read_csv(ROOT / report["trial"] / "episodes_final.csv")
    episodes["episode"] = episodes["episode"].astype(int)
    if sorted(episodes["episode"].tolist()) != expected:
        raise RuntimeError("the new episodes are not validation episodes 0-99")
    paired = {}
    for policy in PAIRED_POLICIES:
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
    return {
        "validation": "validation_L2_4w episodes 0-99, scenario seed 200004",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 200004,
        "uncertainty": "scenario-level for fixed policies; not training-seed uncertainty",
        "reference_retrained": False,
        "trial": report["trial"],
        "ent_coef": 0.05,
        "mean_terminal_wealth": float(episodes["terminal_wealth"].mean()),
        "reference_means": {policy: float(frame["terminal_wealth"].mean()) for policy, frame in frames.items()},
        "paired_terminal_wealth": paired,
    }


def _preflight() -> None:
    defaults = RecurrentPPOHyperparams().to_dict()
    merged = effective_hyperparams("ppo_recurrent", {"ent_coef": 0.05})
    roundtrip = json.loads(json.dumps(merged))
    changed = [key for key, value in roundtrip.items() if value != defaults[key]]
    if changed != ["ent_coef"]:
        raise SystemExit(f"unexpected hyperparameter changes: {changed}")
    if not math.isclose(roundtrip["ent_coef"], 0.05):
        raise SystemExit("entropy coefficient did not survive JSON")
    if not math.isclose(roundtrip["learning_rate"], 0.0003) or roundtrip["lstm_hidden_size"] != 64:
        raise SystemExit("the recurrent baseline settings changed")
    for policy, expected in REFERENCE_MEANS.items():
        frame = _policy_frame(policy)
        if sorted(frame["episode"].tolist()) != list(range(N_EVAL)):
            raise SystemExit(f"{policy} episodes are not validation episodes 0-99")
        mean = float(frame["terminal_wealth"].mean())
        if not math.isclose(mean, expected, rel_tol=0, abs_tol=0.05):
            raise SystemExit(f"{policy} mean wealth was {mean}")


def main() -> None:
    if (ROOT / TRIAL[0]).exists():
        raise SystemExit("the recurrent entropy trial directory already exists")
    _preflight()
    finished: dict[str, Any] | None = None
    try:
        print("starting ent-0p05 ent_coef=0.05", flush=True)
        finished = _run_trial()
        print(
            f"finished steps={finished['actual_timesteps']} wall={finished['wall_seconds']:.1f}s",
            flush=True,
        )
        write_json(ROOT / "paired_comparisons.json", _comparisons(finished))
    except Exception:
        write_json(
            ROOT / "experiment_failure.json",
            {
                "finished": None if finished is None else finished["trial"],
                "traceback": traceback.format_exc(),
            },
        )
        raise
    final = finished["curve"][-1]
    write_json(
        ROOT / "experiment_summary.json",
        {
            "requested_timesteps": HORIZON,
            "ent_coef": 0.05,
            "reference_retrained": False,
            "actual_timesteps": finished["actual_timesteps"],
            "gradient_epochs": finished["counts"]["n_updates_after_learn"],
            "optimizer_steps": finished["counts"]["optimizer_steps"],
            "wall_seconds": finished["wall_seconds"],
            "eval_seconds": finished["runner_eval_seconds"],
            "final_mean_terminal_wealth": final["mean_terminal_wealth"],
            "final_median_terminal_wealth": final["median_terminal_wealth"],
            "final_mean_trading_profit": final["mean_trading_profit"],
            "final_losing_share": final["losing_episode_share"],
            "final_cvar5": final["cvar5_terminal_wealth"],
            "final_mean_spoiled": final["mean_spoiled"],
        },
    )


if __name__ == "__main__":
    main()
