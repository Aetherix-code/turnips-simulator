"""Two direct L2 DQN trials that change only the exploration fraction.

Both use learning_rate 0.0003 and standard DQN. Every checkpoint scores
validation episodes 0-99. The exploration_fraction 0.3 reference is not retrained.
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

from turnip.agents.dqn import DQNPolicy, make_train_env
from turnip.agents.hyperparams import DQNHyperparams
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
    ("explore-0p1", 0.1),
    ("explore-0p5", 0.5),
)
DECAY_END_STEP = {0.1: 20_000, 0.5: 100_000}
REFERENCE_DIR = Path(
    "results/eval/l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/lr-3e-4"
)
BASELINE_DIR = Path("results/eval/l2_dqn_direct_200k_validation_100ep_20261212")
BASELINE_EPISODES = BASELINE_DIR / "episodes_final.csv"
UNIFIED_EPISODES = Path(
    "results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_episodes.csv"
)
PPO_EPISODES = Path(
    "results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/ent-0p05/episodes_final.csv"
)
COMPARISON_POLICIES = (
    "dqn_explore_0p3",
    "dqn",
    "dqn_curriculum",
    "threshold",
    "ppo_ent005_lr3e-4",
    "ppo_recurrent",
    "bayesian_a",
)
PAIRED_POLICIES = ("dqn_explore_0p3", "dqn", "threshold")
REFERENCE_MEANS = {
    "dqn_explore_0p3": 758_405.13,
    "dqn": 333_701.90,
    "dqn_curriculum": 349_364.85,
    "threshold": 398_522.77,
    "ppo_ent005_lr3e-4": 497_155.10,
    "ppo_recurrent": 461_622.41,
    "bayesian_a": 1_296_762.04,
}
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


def _config(name: str, exploration_fraction: float) -> TrialConfig:
    return TrialConfig(
        algorithm="dqn",
        level="L2",
        seed=42,
        hyperparams={"learning_rate": 0.0003, "exploration_fraction": exploration_fraction},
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
    for key in ("train/loss", "train/n_updates", "rollout/exploration_rate"):
        payload[key] = float(values[key]) if key in values else None
    return payload


def _decay_step(fraction: float) -> int:
    for key, step in DECAY_END_STEP.items():
        if math.isclose(fraction, key):
            return step
    raise RuntimeError(f"no decay endpoint for exploration_fraction {fraction}")


def _schedule_epsilon(steps: int, total: int, fraction: float) -> float:
    """SB3 LinearSchedule. Epsilon equals 0.05 once the completed fraction reaches ``fraction``."""
    completed = steps / total
    if completed > fraction:
        return 0.05
    return 1.0 + completed * (0.05 - 1.0) / fraction


def _save_clean(model, path: Path) -> None:
    """Save without pickling the temporary train, collect, or learn wrappers."""
    hidden = {
        name: model.__dict__.pop(name)
        for name in ("learn", "train", "collect_rollouts", "predict")
        if name in model.__dict__
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
        if "predict" in model.__dict__:
            raise RuntimeError("model.predict was attached while saving")
    finally:
        model.__dict__.update(hidden)


def _parameters(model) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.policy.state_dict().items()}


def _q_means(model, observations: np.ndarray) -> list[float]:
    tensor, _vectorized = model.policy.obs_to_tensor(observations)
    network = model.q_net if hasattr(model, "q_net") else model.policy.q_net
    with torch.no_grad():
        values = network(tensor)
    return [float(value) for value in values.detach().cpu().numpy().mean(axis=0)]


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
        self.saturday_liquidated = 0
        self.saturday_not_liquidated = 0


class _TracePolicy:
    def __init__(self, model, collector: _Collector) -> None:
        self.policy = DQNPolicy(model)
        self.collector = collector

    def reset(self, info) -> None:
        self.policy.reset(info)

    def act(self, obs, info) -> int:
        state = info.get("state") if isinstance(info, dict) else None
        action = int(self.policy.act(obs, info))
        collector = self.collector
        collector.actions.append(action)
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
                    else:
                        collector.saturday_liquidated += 1
        return action


def _sunday_by_week(model, sundays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for week in range(4):
        chosen = [row for row in sundays if row["week_index"] == week]
        counts = np.bincount([row["action"] for row in chosen], minlength=5)
        rows.append(
            {
                "week_index": week,
                "n_sundays": int(len(chosen)),
                "action_counts": [int(count) for count in counts[:5]],
                "mean_q": _q_means(model, np.stack([row["observation"] for row in chosen])),
            }
        )
    return rows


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


def _selling_report(collector: _Collector, mean_spoiled: float) -> dict[str, Any]:
    saturday = collector.saturday_decisions
    held = collector.saturday_with_inventory
    left = collector.saturday_not_liquidated
    cleared = collector.saturday_liquidated
    return {
        "auto_liquidate_last_slot": False,
        "selling_rules_modified": False,
        "forced_purchase": False,
        "denominator_weeks": int(saturday),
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
        "saturday_pm_with_inventory": int(held),
        "saturday_pm_unsold": int(left),
        "saturday_pm_complete_liquidation": int(cleared),
        "complete_liquidation_given_inventory": float(cleared / held) if held else None,
        "mean_spoiled": float(mean_spoiled),
    }


def _reward_stats(rewards: list[float]) -> dict[str, float | int | None]:
    if not rewards:
        return {
            "completed_training_episodes": 0,
            "mean_training_return": None,
            "mean_last_100_training_return": None,
        }
    recent = rewards[-100:]
    return {
        "completed_training_episodes": int(len(rewards)),
        "mean_training_return": float(np.mean(rewards)),
        "mean_last_100_training_return": float(np.mean(recent)),
    }


class _Probe:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.counts = {
            "learn_calls": 0,
            "learn_kwargs": [],
            "train_calls": 0,
        }
        self.episode_rewards: list[float] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.pre_learn: dict[str, Any] = {}
        self.saved: list[dict[str, Any]] = []
        self.model = None
        self.fraction = 0.0
        self.endpoint = 0
        self.endpoint_sample: dict[str, Any] | None = None
        self.last_huber: float | None = None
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
        defaults = DQNHyperparams().to_dict()
        hyper = effective["hyperparams"]
        changed = [key for key, value in hyper.items() if value != defaults[key]]
        reference = read_json(REFERENCE_DIR / "effective_config.json")["hyperparams"]
        differs = [key for key, value in hyper.items() if value != reference[key]]
        schedule = model.exploration_schedule
        self.fraction = float(hyper["exploration_fraction"])
        self.endpoint = _decay_step(self.fraction)
        self.pre_learn = {
            "status": read_json(output / "trial_status.json")["status"],
            "declared_horizon": effective["declared_horizon"],
            "learn_calls": read_json(output / "config.json")["learn_calls"],
            "reset_num_timesteps": read_json(output / "config.json")["reset_num_timesteps"],
            "learning_rate": hyper["learning_rate"],
            "changed_from_defaults": changed,
            "differs_from_reference": differs,
            "decay_end_step": self.endpoint,
            "observation_shape": effective["observation_shape"],
            "gamma_built": effective["gamma_built"],
            "n_envs_built": effective["n_envs_built"],
            "device": effective["device"],
            "model_class": effective["model_class"],
            "model_zip_before_learn": (output / "model.zip").exists(),
            "exploration_initial_eps": hyper["exploration_initial_eps"],
            "exploration_final_eps": hyper["exploration_final_eps"],
            "exploration_fraction": hyper["exploration_fraction"],
            "schedule_end_fraction": float(schedule.end_fraction),
            "schedule_start": float(schedule.start),
            "schedule_end": float(schedule.end),
        }
        self._wrap(model)
        try:
            execute_learn(model, total, callback)
            self.counts["n_updates_after_learn"] = int(model._n_updates)
            self.counts["num_timesteps_after_learn"] = int(model.num_timesteps)
            self.counts["total_timesteps_attribute"] = int(model._total_timesteps)
            buffer = model.replay_buffer
            self.counts["replay_size_after_learn"] = int(buffer.size()) if buffer is not None else 0
            self.counts["replay_capacity"] = int(model.buffer_size)
            self.counts["exploration_rate_after_learn"] = float(model.exploration_rate)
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
        original_on_step = self.callback._on_step

        def counted_step():
            infos = self.callback.locals.get("infos") or []
            for info in infos:
                episode = info.get("episode") if isinstance(info, dict) else None
                if isinstance(episode, dict) and "r" in episode:
                    probe.episode_rewards.append(float(episode["r"]))
            return original_on_step()

        self.callback._on_step = counted_step
        original_train = self.callback._original_train

        def counted_train(*args, **kwargs):
            probe.counts["train_calls"] += 1
            result = original_train(*args, **kwargs)
            logged = _logged(model)
            probe.last_huber = logged.get("train/loss")
            steps = int(model.num_timesteps)
            if steps == probe.endpoint and probe.endpoint_sample is None:
                total = int(model._total_timesteps)
                rate = float(model.exploration_rate)
                probe.endpoint_sample = {
                    "actual_timesteps": steps,
                    "declared_horizon": total,
                    "exploration_rate": rate,
                    "schedule_value": float(model.exploration_schedule(1.0 - steps / float(HORIZON))),
                    "expected_exploration_rate": _schedule_epsilon(steps, HORIZON, probe.fraction),
                }
                print(f"  decay endpoint steps={steps} eps={rate:.6f} horizon={total}", flush=True)
            return result

        self.callback._original_train = counted_train
        original_eval = self.callback.evaluate

        def wrapped_eval(eval_model, env, **kwargs):
            steps = int(eval_model.num_timesteps)
            total = int(eval_model._total_timesteps)
            logged = _logged(eval_model)
            huber = probe.last_huber if probe.last_huber is not None else logged.get("train/loss")
            rewards = _reward_stats(probe.episode_rewards)
            buffer = eval_model.replay_buffer
            training = {
                "actual_timesteps": steps,
                "declared_horizon": total,
                "gradient_updates": int(eval_model._n_updates),
                "replay_size": int(buffer.size()) if buffer is not None else 0,
                "replay_capacity": int(eval_model.buffer_size),
                "exploration_rate": float(eval_model.exploration_rate),
                "expected_exploration_rate": _schedule_epsilon(steps, total, probe.fraction),
                "huber_loss": None if huber is None else float(huber),
                **rewards,
            }
            metrics = original_eval(eval_model, env, **kwargs)
            if int(eval_model.num_timesteps) != steps:
                raise RuntimeError("validation rollout changed num_timesteps")
            episodes, collector, sunday, seed, scenario_name = _rollout(
                eval_model, probe.callback.config.trial_id
            )
            rollout_mean = float(episodes["terminal_wealth"].mean())
            if not math.isclose(rollout_mean, float(metrics["mean"]), abs_tol=0.05):
                raise RuntimeError("extra validation rollout disagreed with the checkpoint score")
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
                        "sunday_by_week": sunday,
                        "selling": _selling_report(collector, mean_spoiled)
                        if milestone == 200_000
                        else None,
                    }
                )
            training["sunday_by_week"] = sunday
            training["scenario_seed"] = seed
            training["scenario_name"] = scenario_name
            training["n_validation_episodes"] = metrics["n_episodes"]
            probe.diagnostics.append(training)
            print(
                f"  checkpoint steps={steps} wealth={metrics['mean']:.1f} "
                f"median={metrics['median']:.1f} losing={metrics['losing_share']:.3f} "
                f"cvar={metrics['cvar5']:.1f} spoiled={metrics['mean_spoiled']:.2f} "
                f"eps={training['exploration_rate']:.4f} updates={training['gradient_updates']}",
                flush=True,
            )
            return metrics

        self.callback.evaluate = wrapped_eval


def _load_matches(saved: dict[str, Any]) -> dict[str, Any]:
    from stable_baselines3 import DQN

    loaded = DQN.load(saved["path"], env=make_train_env("L2"), device="cpu")
    loaded_state = _parameters(loaded)
    parameters_match = saved["parameters"].keys() == loaded_state.keys() and all(
        torch.equal(saved["parameters"][key], loaded_state[key]) for key in saved["parameters"]
    )
    _episodes, collector, _sunday, _seed, _name = _rollout(loaded, "loaded")
    return {
        "path": saved["path"],
        "actual_timesteps": saved["actual_timesteps"],
        "loaded_num_timesteps": int(loaded.num_timesteps),
        "timesteps_match": int(loaded.num_timesteps) == saved["actual_timesteps"],
        "parameters_match": parameters_match,
        "validation_actions_match": collector.actions == saved["actions"],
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
                "mean_sunday_q": metrics["diagnostics"]["mean_sunday_q"],
            }
        )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check(report: dict[str, Any], exploration_fraction: float) -> None:
    pre = report["pre_learn"]
    counts = report["counts"]
    endpoint = report["decay_endpoint"]
    _require(isinstance(endpoint, dict), "the decay endpoint was not observed")
    _require(math.isclose(pre["learning_rate"], 0.0003), "saved learning rate differs")
    _require(math.isclose(pre["exploration_fraction"], exploration_fraction), "saved exploration fraction differs")
    _require(
        set(pre["changed_from_defaults"]) == {"learning_rate", "exploration_fraction"},
        "unexpected hyperparameter changes",
    )
    _require(pre["differs_from_reference"] == ["exploration_fraction"], "the trial changed more than exploration_fraction")
    _require(pre["status"] == "running", "configuration was not saved before learn")
    _require(pre["declared_horizon"] == HORIZON, "declared horizon changed")
    _require(pre["learn_calls"] == 1 and pre["reset_num_timesteps"] is True, "learn contract changed")
    _require(pre["observation_shape"] == [54], "observation was not the L2 history vector")
    _require(pre["model_class"] == "DQN", "model was not standard DQN")
    _require(
        pre["gamma_built"] == 1.0 and pre["n_envs_built"] == 1 and pre["device"] == "cpu",
        "runtime setup changed",
    )
    _require(pre["model_zip_before_learn"] is False, "a model existed before training")
    _require(math.isclose(pre["schedule_end_fraction"], exploration_fraction), "epsilon schedule fraction changed")
    _require(math.isclose(pre["schedule_start"], 1.0), "epsilon schedule start changed")
    _require(math.isclose(pre["schedule_end"], 0.05), "epsilon schedule end changed")
    _require(endpoint["actual_timesteps"] == _decay_step(exploration_fraction), "decay endpoint step differed")
    _require(endpoint["declared_horizon"] == HORIZON, "the horizon changed before epsilon reached 0.05")
    _require(math.isclose(endpoint["exploration_rate"], 0.05, abs_tol=1e-8), "epsilon was not 0.05 at the decay endpoint")
    _require(math.isclose(endpoint["schedule_value"], 0.05, abs_tol=1e-8), "schedule value was not 0.05 at the decay endpoint")
    _require(counts["learn_calls"] == 1, "more than one learn call ran")
    _require(
        counts["learn_kwargs"] == [{"total_timesteps": HORIZON, "reset_num_timesteps": True}],
        "learn arguments differed from one full-horizon call",
    )
    _require(counts["total_timesteps_attribute"] == HORIZON, "the epsilon horizon changed")
    _require(report["actual_timesteps"] == HORIZON, f"actual steps were {report['actual_timesteps']}")
    _require(report["status"] == "completed" and report["pruned_at_milestone"] is None, "trial did not complete")
    _require([row["milestone"] for row in report["curve"]] == MILESTONES, "checkpoint milestones differed")
    _require(
        [row["actual_timesteps"] for row in report["curve"]] == MILESTONES,
        "a checkpoint did not land on its requested step",
    )
    _require(
        all(row["checkpoint_timing"] == "after_gradient_update" for row in report["curve"]),
        "a checkpoint was not scored after its gradient update",
    )
    _require(
        all(row["gradient_update_applied"] is True for row in report["curve"]),
        "a checkpoint preceded its update",
    )
    _require(
        all(row["n_episodes"] == 100 and row["scenario_seed"] == 200004 for row in report["curve"]),
        "validation slice changed",
    )
    for row in report["checkpoint_training"]:
        _require(row["declared_horizon"] == HORIZON, "a checkpoint saw a different learn horizon")
        _require(
            math.isclose(row["exploration_rate"], row["expected_exploration_rate"], abs_tol=1e-8),
            "exploration rate does not follow the 200000-step schedule",
        )
        _require(row["completed_training_episodes"] > 0, "training episode returns were not recorded")
        _require(row["huber_loss"] is not None, "Huber loss was missing at a checkpoint")
    _require(
        [item["milestone"] for item in report["saved_models"]] == [100000, 150000, 200000],
        "model checkpoints were not kept",
    )
    for item in report["save_load"]:
        _require(item["timesteps_match"] and item["parameters_match"], f"save-load mismatch for {item['path']}")
        _require(item["validation_actions_match"], f"loaded actions differ for {item['path']}")
        _require(item["n_validation_actions"] == 5200, "validation rollout length changed")
        _require(item["predict_attached_on_loaded_model"] is False, "loaded model has a shadowed predict")


def _run_trial(name: str, exploration_fraction: float) -> dict[str, Any]:
    config = _config(name, exploration_fraction)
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
    from stable_baselines3 import DQN

    final_loaded = DQN.load(config.output_dir / "model.zip", env=make_train_env("L2"), device="cpu")
    final_parameters = _parameters(probe.model)
    loaded_parameters = _parameters(final_loaded)
    loaded_actions = _rollout(final_loaded, "final-loaded")[1].actions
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
            "validation_actions_match": loaded_actions == final["actions"],
            "n_validation_actions": len(final["actions"]),
            "predict_attached_on_loaded_model": "predict" in final_loaded.__dict__,
        }
    )
    report = {
        "trial": name,
        "learning_rate": 0.0003,
        "exploration_fraction": exploration_fraction,
        "double_dqn": False,
        "wall_seconds": wall,
        "runner_runtime_seconds": summary["runtime_seconds"],
        "runner_eval_seconds": summary["eval_seconds"],
        "status": read_json(config.output_dir / "trial_status.json")["status"],
        "actual_timesteps": summary["actual_timesteps"],
        "pruned_at_milestone": summary["pruned_at_milestone"],
        "decay_endpoint": probe.endpoint_sample,
        "pre_learn": probe.pre_learn,
        "counts": probe.counts,
        "final_training_returns": _reward_stats(probe.episode_rewards),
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
    _check(report, exploration_fraction)
    return report


def _policy_frame(policy: str) -> pd.DataFrame:
    if policy == "dqn":
        frame = pd.read_csv(BASELINE_EPISODES)
    elif policy == "dqn_explore_0p3":
        frame = pd.read_csv(REFERENCE_DIR / "episodes_final.csv")
    elif policy == "ppo_ent005_lr3e-4":
        frame = pd.read_csv(PPO_EPISODES)
    else:
        unified = pd.read_csv(UNIFIED_EPISODES)
        frame = unified.loc[unified["policy"] == policy].copy()
    frame["episode"] = frame["episode"].astype(int)
    return frame


def _saved_reference() -> dict[str, Any]:
    report = read_json(REFERENCE_DIR / "experiment_report.json")
    selling = report.get("selling")
    if not isinstance(selling, dict):
        raise RuntimeError("the exploration_fraction 0.3 selling diagnostics are missing")
    final = report["curve"][-1]
    return {
        "source_report": str(REFERENCE_DIR / "experiment_report.json"),
        "source_episodes": str(REFERENCE_DIR / "episodes_final.csv"),
        "retrained": False,
        "learning_rate": 0.0003,
        "exploration_fraction": 0.3,
        "final_metrics": {
            "mean_terminal_wealth": final["mean_terminal_wealth"],
            "median_terminal_wealth": final["median_terminal_wealth"],
            "mean_trading_profit": final["mean_trading_profit"],
            "losing_episode_share": final["losing_episode_share"],
            "cvar5_terminal_wealth": final["cvar5_terminal_wealth"],
            "mean_spoiled": final["mean_spoiled"],
        },
        "selling": selling,
    }


def _comparisons(reports: list[dict[str, Any]]) -> dict[str, Any]:
    frames = {policy: _policy_frame(policy) for policy in COMPARISON_POLICIES}
    expected = list(range(N_EVAL))
    for policy, frame in frames.items():
        if sorted(frame["episode"].tolist()) != expected:
            raise RuntimeError(f"{policy} episodes are not validation episodes 0-99")
        mean = float(frame["terminal_wealth"].mean())
        if not math.isclose(mean, REFERENCE_MEANS[policy], rel_tol=0, abs_tol=0.05):
            raise RuntimeError(f"{policy} mean wealth was {mean}")
    rows = []
    for report in reports:
        episodes = pd.read_csv(ROOT / report["trial"] / "episodes_final.csv")
        episodes["episode"] = episodes["episode"].astype(int)
        if sorted(episodes["episode"].tolist()) != expected:
            raise RuntimeError(f"{report['trial']} episodes are not 0-99")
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
        rows.append(
            {
                "trial": report["trial"],
                "learning_rate": 0.0003,
                "exploration_fraction": report["exploration_fraction"],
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
        "uncertainty": "scenario-level for fixed policies; not training-seed uncertainty",
        "reference_retrained": False,
        "trials": rows,
    }


def _preflight() -> None:
    defaults = DQNHyperparams().to_dict()
    reference = read_json(REFERENCE_DIR / "effective_config.json")["hyperparams"]
    if not math.isclose(reference["learning_rate"], 0.0003) or not math.isclose(
        reference["exploration_fraction"], 0.3
    ):
        raise SystemExit("the saved reference is not learning_rate 0.0003 and exploration_fraction 0.3")
    for _name, fraction in TRIALS:
        merged = effective_hyperparams(
            "dqn", {"learning_rate": 0.0003, "exploration_fraction": fraction}
        )
        roundtrip = json.loads(json.dumps(merged))
        changed = [key for key, value in roundtrip.items() if value != defaults[key]]
        if set(changed) != {"learning_rate", "exploration_fraction"}:
            raise SystemExit(f"unexpected hyperparameter changes for {fraction}: {changed}")
        differ = [key for key, value in roundtrip.items() if value != reference[key]]
        if differ != ["exploration_fraction"]:
            raise SystemExit(f"trial differs from the reference in {differ}")
        endpoint = _decay_step(fraction)
        if not math.isclose(_schedule_epsilon(endpoint, HORIZON, fraction), 0.05, abs_tol=1e-12):
            raise SystemExit(f"epsilon does not reach 0.05 at step {endpoint}")
        earlier = _schedule_epsilon(endpoint - 4, HORIZON, fraction)
        if not earlier > 0.05:
            raise SystemExit(f"epsilon already reached 0.05 before step {endpoint}")
    for policy, expected in REFERENCE_MEANS.items():
        frame = _policy_frame(policy)
        if sorted(frame["episode"].tolist()) != list(range(N_EVAL)):
            raise SystemExit(f"{policy} episodes are not validation episodes 0-99")
        mean = float(frame["terminal_wealth"].mean())
        if not math.isclose(mean, expected, rel_tol=0, abs_tol=0.05):
            raise SystemExit(f"{policy} mean wealth was {mean}")


def main() -> None:
    if any((ROOT / name).exists() for name, _fraction in TRIALS):
        raise SystemExit("an exploration-fraction trial directory already exists")
    if not (REFERENCE_DIR / "experiment_report.json").exists():
        raise SystemExit("the exploration_fraction 0.3 reference report is missing")
    _preflight()
    reference = _saved_reference()
    write_json(ROOT / "reference_explore_0p3.json", reference)
    print("reusing saved exploration_fraction=0.3 diagnostics", flush=True)
    finished = []
    try:
        for name, exploration_fraction in TRIALS:
            print(f"starting {name} exploration_fraction={exploration_fraction}", flush=True)
            finished.append(_run_trial(name, exploration_fraction))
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
            "learning_rate": 0.0003,
            "double_dqn": False,
            "n_validation_episodes_every_checkpoint": N_EVAL,
            "reference_report": str(REFERENCE_DIR / "experiment_report.json"),
            "reference_retrained": False,
            "trials": [
                {
                    "trial": row["trial"],
                    "exploration_fraction": row["exploration_fraction"],
                    "decay_end_step": row["decay_endpoint"]["actual_timesteps"],
                    "decay_end_exploration_rate": row["decay_endpoint"]["exploration_rate"],
                    "actual_timesteps": row["actual_timesteps"],
                    "gradient_updates": row["counts"]["n_updates_after_learn"],
                    "replay_size": row["counts"]["replay_size_after_learn"],
                    "completed_training_episodes": row["final_training_returns"][
                        "completed_training_episodes"
                    ],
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
