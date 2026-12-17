"""Remaining L2 smoke trials after the recurrent-state fix.

Declared budget: Recurrent PPO 512 and pruned PPO 512. The pruned trial stops
at 256 steps. Numeric returns are infrastructure diagnostics.
"""

from __future__ import annotations

import copy
import hashlib
import random
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from turnip.agents.dqn import DQNPolicy
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.ppo import PPOPolicy
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    load_recurrent_ppo,
)
from turnip.agents.trial_config import TrialConfig, read_json, validation_slice, write_json
from turnip.agents.trial_runner import (
    DQN_AFTER_UPDATE,
    DQN_NO_UPDATE,
    ON_POLICY_TIMING,
    TrialRunner,
    execute_learn,
)
from turnip.rollout import run_policy

ROOT = Path(__file__).resolve().parent
HORIZONS = {
    "ppo_recurrent_complete": 512,
    "ppo_pruned": 512,
}
TRAINING_BUDGET = 512 + 512

REPLAY_FIELDS = (
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "dones",
    "timeouts",
)
ROLLOUT_FIELDS = (
    "observations",
    "actions",
    "rewards",
    "returns",
    "episode_starts",
    "values",
    "log_probs",
    "advantages",
    "hidden_states_pi",
    "cell_states_pi",
    "hidden_states_vf",
    "cell_states_vf",
)


def _config(name: str, algorithm: str, milestones: list[int]) -> TrialConfig:
    return TrialConfig(
        algorithm=algorithm,
        level="L2",
        seed=42,
        hyperparams={},
        total_timesteps=HORIZONS[name],
        milestones=milestones,
        n_validation_episodes=1,
        validation_offset=0,
        trial_id=name,
        output_dir=ROOT / name,
    )


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.shape == right.shape
            and np.array_equal(left, right)
        )
    if torch.is_tensor(left) or torch.is_tensor(right):
        return torch.is_tensor(left) and torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _copy_np_state():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return (kind, np.array(keys, copy=True), pos, has_gauss, cached)


def _turnip_env(model):
    env = model.get_env().envs[0]
    seen = []
    while not hasattr(env, "_phase"):
        seen.append(type(env).__name__)
        inner = getattr(env, "env", None)
        if inner is None or inner is env:
            raise RuntimeError(f"training environment was not found under {seen}")
        env = inner
    return env


def _clone_arrays(obj, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    cloned = {}
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, np.ndarray):
            cloned[name] = np.array(value, copy=True)
    return cloned


def _clone_lstm(model):
    states = getattr(model, "_last_lstm_states", None)
    if states is None:
        return None

    def pack(pair):
        return tuple(tensor.detach().clone() for tensor in pair)

    return (pack(states.pi), pack(states.vf))


def _clone_parameters(model) -> dict[str, torch.Tensor]:
    return {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.policy.state_dict().items()
    }


def _parameter_digest(model) -> str:
    hasher = hashlib.sha256()
    for key, tensor in model.policy.state_dict().items():
        hasher.update(key.encode())
        hasher.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
    return hasher.hexdigest()


def _snapshot(model) -> dict[str, Any]:
    env = _turnip_env(model)
    monitor = model.get_env().envs[0]
    replay = getattr(model, "replay_buffer", None)
    rollout = getattr(model, "rollout_buffer", None)
    starts = getattr(model, "_last_episode_starts", None)
    return {
        "python": random.getstate(),
        "numpy": _copy_np_state(),
        "torch": torch.get_rng_state().clone(),
        "policy_training": bool(model.policy.training),
        "parameters": _clone_parameters(model),
        "optimizer": copy.deepcopy(model.policy.optimizer.state_dict()),
        "replay_pos": None if replay is None else int(replay.pos),
        "replay_full": None if replay is None else bool(replay.full),
        "replay": None if replay is None else _clone_arrays(replay, REPLAY_FIELDS),
        "rollout_pos": None if rollout is None else int(rollout.pos),
        "rollout_full": None if rollout is None else bool(rollout.full),
        "rollout_generator_ready": None
        if rollout is None
        else bool(getattr(rollout, "generator_ready", False)),
        "rollout": None if rollout is None else _clone_arrays(rollout, ROLLOUT_FIELDS),
        "lstm": _clone_lstm(model),
        "episode_starts": None if starts is None else np.array(starts, copy=True),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(getattr(model, "_n_updates", 0)),
        "train_env_id": id(env),
        "train_env": {
            "phase": int(env._phase),
            "week_index": int(env._week_index),
            "held": int(env._held),
            "bells": int(env._bells),
            "bought": int(env._bought),
            "spent": int(env._spent),
            "started": bool(env._started),
            "week_log_len": len(env._week_log),
            "np_random": copy.deepcopy(env.np_random.bit_generator.state),
        },
        "last_obs": None if model._last_obs is None else np.array(model._last_obs, copy=True),
        "monitor_total_steps": getattr(monitor, "total_steps", None),
    }


def _compare_snapshot(before: dict[str, Any], after: dict[str, Any]) -> dict[str, bool]:
    keys = (
        "python",
        "numpy",
        "torch",
        "policy_training",
        "parameters",
        "optimizer",
        "replay_pos",
        "replay_full",
        "replay",
        "rollout_pos",
        "rollout_full",
        "rollout_generator_ready",
        "rollout",
        "lstm",
        "episode_starts",
        "num_timesteps",
        "n_updates",
        "train_env_id",
        "train_env",
        "last_obs",
        "monitor_total_steps",
    )
    return {key: _same(before[key], after[key]) for key in keys}


def _expected_epsilon(model, steps: int) -> float:
    remaining = 1.0 - float(steps) / float(model._total_timesteps)
    return float(model.exploration_schedule(remaining))


def _policy_factory(model, algorithm: str, trace: list | None = None):
    def factory():
        if algorithm == "dqn":
            return DQNPolicy(model)
        if algorithm == "ppo":
            return PPOPolicy(model)
        return RecurrentPPOPolicy(model, trace=trace)

    return factory


def _validation_actions(model, algorithm: str, n_episodes: int = 1) -> list[int]:
    env = make_dqn_env("L2") if algorithm == "dqn" else make_ppo_env("L2")
    scenario = validation_slice("L2", n_episodes, 0)
    actions: list[int] = []

    class _Tap:
        def __init__(self) -> None:
            self.policy = _policy_factory(model, algorithm)()

        def reset(self, info) -> None:
            self.policy.reset(info)

        def act(self, obs, info) -> int:
            action = int(self.policy.act(obs, info))
            actions.append(action)
            return action

    run_policy(env, _Tap, scenario, policy_name=algorithm)
    return actions


def _recurrent_trace(model, n_episodes: int) -> list[dict[str, Any]]:
    env = make_ppo_env("L2")
    scenario = validation_slice("L2", n_episodes, 0)
    trace: list[dict[str, Any]] = []

    def factory():
        return RecurrentPPOPolicy(model, trace=trace)

    run_policy(env, factory, scenario, policy_name="ppo_recurrent")
    return trace


def _state_chain_holds(trace: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [
        index
        for index, row in enumerate(trace)
        if bool(np.asarray(row["episode_start"]).reshape(-1)[0])
    ]
    carried = True
    reset = True
    week_boundaries = [index for index in range(len(trace)) if index % 52 in {13, 26, 39}]
    week_boundary_continued = bool(week_boundaries) and all(
        not bool(np.asarray(trace[index]["episode_start"]).reshape(-1)[0]) for index in week_boundaries
    )
    for index, row in enumerate(trace):
        started = bool(np.asarray(row["episode_start"]).reshape(-1)[0])
        if started:
            if row["in_state"] is not None:
                reset = False
            continue
        if row["in_state"] is None or not _same(trace[index - 1]["out_state"], row["in_state"]):
            carried = False
    return {
        "n_decisions": len(trace),
        "episode_start_indices": starts,
        "state_carried_within_episode": carried,
        "state_reset_at_episode_start": reset,
        "week_boundary_is_not_episode_start": week_boundary_continued,
    }


class _Probe:
    def __init__(self, callback, horizon: int) -> None:
        self.callback = callback
        self.horizon = horizon
        self.counts = {
            "learn_calls": 0,
            "learn_kwargs": [],
            "real_rollouts": 0,
            "stopped_rollouts": 0,
            "train_calls": 0,
            "optimizer_steps": 0,
        }
        self.pre_learn: dict[str, Any] = {}
        self.initial_digest = ""
        self.checkpoints: list[dict[str, Any]] = []
        self.isolation: list[dict[str, Any]] = []
        self.model = None
        self._restore: list[tuple[Any, str, bool, Any]] = []

    def install(self, model) -> None:
        self.model = model
        output = self.callback.config.output_dir
        config = read_json(output / "config.json")
        effective = read_json(output / "effective_config.json")
        status = read_json(output / "trial_status.json")
        self.pre_learn = {
            "status": status["status"],
            "config_declared_horizon": config["declared_horizon"],
            "config_learn_calls": config["learn_calls"],
            "config_reset_num_timesteps": config["reset_num_timesteps"],
            "effective_declared_horizon": effective["declared_horizon"],
            "effective_total_timesteps": effective["total_timesteps"],
            "gamma_built": effective["gamma_built"],
            "n_envs_built": effective["n_envs_built"],
            "device": effective["device"],
            "observation_shape": effective["observation_shape"],
            "checkpoints_ready": (output / "checkpoints").is_dir(),
            "model_zip_before_learn": (output / "model.zip").exists(),
        }
        self.initial_digest = _parameter_digest(model)
        self._wrap_learn(model)
        self._wrap_collect(model)
        self._wrap_train()
        self._wrap_optimizer(model)
        self._wrap_evaluate()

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

    def _wrap_learn(self, model) -> None:
        original = model.learn
        probe = self

        def wrapped(*args, **kwargs):
            probe.counts["learn_calls"] += 1
            probe.counts["learn_kwargs"].append(
                {
                    "total_timesteps": kwargs.get("total_timesteps", args[0] if args else None),
                    "reset_num_timesteps": kwargs.get("reset_num_timesteps"),
                }
            )
            result = original(*args, **kwargs)
            probe.counts["total_timesteps_attribute"] = int(model._total_timesteps)
            probe.counts["num_timesteps_after_learn"] = int(model.num_timesteps)
            probe.counts["n_updates_after_learn"] = int(model._n_updates)
            return result

        self._remember(model, "learn", wrapped)

    def _wrap_collect(self, model) -> None:
        original = self.callback._original_collect
        probe = self

        def counted_collect(*args, **kwargs):
            probe.counts["real_rollouts"] += 1
            return original(*args, **kwargs)

        self.callback._original_collect = counted_collect
        installed = model.collect_rollouts

        def counted_entry(*args, **kwargs):
            if probe.callback.stop_requested:
                probe.counts["stopped_rollouts"] += 1
            return installed(*args, **kwargs)

        self._remember(model, "collect_rollouts", counted_entry)

    def _wrap_train(self) -> None:
        original = self.callback._original_train
        probe = self

        def counted_train(*args, **kwargs):
            probe.counts["train_calls"] += 1
            return original(*args, **kwargs)

        self.callback._original_train = counted_train

    def _wrap_optimizer(self, model) -> None:
        optimizer = model.policy.optimizer
        original = optimizer.step
        probe = self

        def counted_step(*args, **kwargs):
            probe.counts["optimizer_steps"] += 1
            return original(*args, **kwargs)

        self._remember(optimizer, "step", counted_step)

    def _wrap_evaluate(self) -> None:
        original = self.callback.evaluate
        probe = self

        def wrapped(model, env, **kwargs):
            if env is not probe.callback.eval_env:
                raise RuntimeError("evaluation received the training environment")
            if id(env) == probe._train_id(model):
                raise RuntimeError("evaluation environment is the live training environment")
            if int(model._total_timesteps) != probe.horizon:
                raise RuntimeError(
                    f"declared horizon changed to {model._total_timesteps}, expected {probe.horizon}"
                )
            before = _snapshot(model)
            started = time.perf_counter()
            metrics = original(model, env, **kwargs)
            elapsed = time.perf_counter() - started
            after = _snapshot(model)
            comparison = _compare_snapshot(before, after)
            row = {
                "actual_timesteps": int(model.num_timesteps),
                "declared_horizon": int(model._total_timesteps),
                "progress_remaining": float(model._current_progress_remaining),
                "n_updates": int(model._n_updates),
                "train_calls": probe.counts["train_calls"],
                "real_rollouts": probe.counts["real_rollouts"],
                "optimizer_steps": probe.counts["optimizer_steps"],
                "parameter_digest": _parameter_digest(model),
                "predict_in_instance_dict": "predict" in model.__dict__,
                "replay_pos": before["replay_pos"],
                "rollout_pos": before["rollout_pos"],
                "eval_seconds": elapsed,
                "objective_name": metrics["objective_name"],
                "objective_diagnostic": metrics["objective"],
                "isolation": comparison,
            }
            states = getattr(model, "_last_lstm_states", None)
            row["lstm_type"] = None if states is None else type(states).__name__
            row["lstm_has_pi"] = bool(states is not None and hasattr(states, "pi"))
            row["lstm_has_vf"] = bool(states is not None and hasattr(states, "vf"))
            if hasattr(model, "exploration_rate"):
                measured = float(model.exploration_rate)
                scheduled = _expected_epsilon(model, int(model.num_timesteps))
                short_horizon = float(
                    model.exploration_schedule(1.0 - float(model.num_timesteps) / float(model.num_timesteps))
                )
                row["exploration_rate"] = measured
                row["exploration_rate_for_declared_horizon"] = scheduled
                row["exploration_rate_if_horizon_were_current_step"] = short_horizon
                row["exploration_matches_declared_horizon"] = measured == scheduled
            probe.checkpoints.append(row)
            probe.isolation.append(
                {
                    "actual_timesteps": row["actual_timesteps"],
                    "unchanged": comparison,
                    "all_unchanged": all(comparison.values()),
                }
            )
            return metrics

        self.callback.evaluate = wrapped

    def _train_id(self, model) -> int:
        return id(_turnip_env(model))

    def learn(self, model, total: int, callback) -> None:
        if total != self.horizon:
            raise RuntimeError(f"learn horizon {total} does not match declared {self.horizon}")
        if callback is not self.callback:
            raise RuntimeError("runner passed a different callback")
        self.install(model)
        try:
            execute_learn(model, total, callback)
        finally:
            self.restore()


def _load(algorithm: str, path: Path):
    if algorithm == "dqn":
        from stable_baselines3 import DQN

        return DQN.load(path, env=make_dqn_env("L2"), device="cpu")
    if algorithm == "ppo":
        from stable_baselines3 import PPO

        return PPO.load(path, env=make_ppo_env("L2"), device="cpu")
    loaded = load_recurrent_ppo(path)
    assert_predict_integrity(loaded)
    return loaded


def _save_load_report(model, algorithm: str, path: Path) -> dict[str, Any]:
    loaded = _load(algorithm, path)
    live_actions = _validation_actions(model, algorithm)
    loaded_once = _validation_actions(loaded, algorithm)
    loaded_twice = _validation_actions(loaded, algorithm)
    report = {
        "live_num_timesteps": int(model.num_timesteps),
        "loaded_num_timesteps": int(loaded.num_timesteps),
        "timesteps_match": int(loaded.num_timesteps) == int(model.num_timesteps),
        "parameters_match": _same(_clone_parameters(model), _clone_parameters(loaded)),
        "predict_attached_on_live_model": "predict" in model.__dict__,
        "predict_attached_on_loaded_model": "predict" in loaded.__dict__,
        "validation_actions_match_live_and_loaded": live_actions == loaded_once,
        "loaded_validation_actions_are_repeatable": loaded_once == loaded_twice,
        "n_validation_actions": len(live_actions),
    }
    if algorithm == "ppo_recurrent":
        trace = _recurrent_trace(loaded, 2)
        report["two_episode_trace"] = _state_chain_holds(trace)
        report["loaded_hidden_size"] = int(loaded.policy.lstm_actor.hidden_size)
        report["loaded_shared_lstm"] = bool(loaded.policy.shared_lstm)
        report["loaded_enable_critic_lstm"] = bool(loaded.policy.enable_critic_lstm)
    if algorithm == "dqn":
        report["loaded_replay_buffer_pos"] = int(loaded.replay_buffer.pos)
        report["loaded_replay_buffer_is_empty"] = int(loaded.replay_buffer.pos) == 0
    return report


def _checkpoint_files(config: TrialConfig) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((config.output_dir / "checkpoints").glob("*.json")):
        payload = read_json(path)
        rows.append(
            {
                "file": path.name,
                "milestone": payload["milestone"],
                "actual_timesteps": payload["actual_timesteps"],
                "checkpoint_timing": payload["checkpoint_timing"],
                "gradient_update_applied": payload["gradient_update_applied"],
                "declared_horizon": payload["declared_horizon"],
            }
        )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _run_one(name: str, algorithm: str, milestones: list[int], prune) -> dict[str, Any]:
    config = _config(name, algorithm, milestones)
    probe_box: dict[str, _Probe] = {}

    def learn(model, total, callback):
        probe = _Probe(callback, config.declared_horizon)
        probe_box["probe"] = probe
        probe.learn(model, total, callback)

    def milestone_prune(metrics: dict[str, Any]) -> bool:
        probe = probe_box["probe"]
        steps = probe.checkpoints[-1]["actual_timesteps"]
        del metrics
        return steps == 256

    started = time.perf_counter()
    summary = TrialRunner(config).run(
        learn=learn,
        prune=milestone_prune if prune else None,
    )
    wall = time.perf_counter() - started
    probe = probe_box["probe"]
    files = _checkpoint_files(config)
    status = read_json(config.output_dir / "trial_status.json")
    report: dict[str, Any] = {
        "trial": name,
        "algorithm": algorithm,
        "requested_timesteps": config.total_timesteps,
        "wall_seconds": wall,
        "runner_runtime_seconds": summary["runtime_seconds"],
        "runner_eval_seconds": summary["eval_seconds"],
        "status": status["status"],
        "summary_status": summary["status"],
        "actual_timesteps": summary["actual_timesteps"],
        "pruned_at_milestone": summary["pruned_at_milestone"],
        "pre_learn": probe.pre_learn,
        "counts": probe.counts,
        "initial_parameter_digest": probe.initial_digest,
        "live_checkpoints": probe.checkpoints,
        "checkpoint_files": files,
    }
    try:
        report["save_load"] = _save_load_report(probe.model, algorithm, config.output_dir / "model.zip")
        write_json(config.output_dir / "smoke_verification.json", _public(report))
        _check(report, prune)
    except Exception:
        if "save_load" not in report:
            report["save_load"] = {"error": traceback.format_exc()}
        write_json(config.output_dir / "smoke_verification.json", _public(report))
        raise
    return report


def _public(report: dict[str, Any]) -> dict[str, Any]:
    """Drop bulky nested equality maps from the on-disk copy."""
    copied = copy.deepcopy(report)
    for row in copied["live_checkpoints"]:
        row["isolation_failures"] = [
            key for key, ok in row.pop("isolation").items() if not ok
        ]
    return copied


def _check(report: dict[str, Any], prune: bool) -> None:
    counts = report["counts"]
    horizon = report["requested_timesteps"]
    pre = report["pre_learn"]
    _require(pre["status"] == "running", "status before learn was not running")
    _require(pre["config_declared_horizon"] == horizon, "config horizon was not saved before learn")
    _require(pre["effective_declared_horizon"] == horizon, "effective horizon missing before learn")
    _require(pre["config_learn_calls"] == 1, "config did not declare one learn call")
    _require(pre["config_reset_num_timesteps"] is True, "config did not request a fresh step counter")
    _require(pre["gamma_built"] == 1.0, "built gamma was not 1")
    _require(pre["n_envs_built"] == 1, "built environment count was not 1")
    _require(pre["device"] == "cpu", "built device was not cpu")
    _require(pre["checkpoints_ready"] is True, "checkpoint directory was missing before learn")
    _require(pre["model_zip_before_learn"] is False, "a model zip existed before learn")
    _require(counts["learn_calls"] == 1, f"learn calls were {counts['learn_calls']}")
    _require(
        counts["learn_kwargs"] == [{"total_timesteps": horizon, "reset_num_timesteps": True}],
        f"learn arguments were {counts['learn_kwargs']}",
    )
    _require(counts["total_timesteps_attribute"] == horizon, "model horizon changed during learn")
    _require(all(row["declared_horizon"] == horizon for row in report["live_checkpoints"]), "checkpoint horizon drifted")
    _require(all(not row["predict_in_instance_dict"] for row in report["live_checkpoints"]), "predict was attached")
    _require(all(row["isolation"] and all(row["isolation"].values()) for row in report["live_checkpoints"]), "evaluation changed training state")
    _require(report["status"] == report["summary_status"], "status files disagree")
    save = report["save_load"]
    _require(save["timesteps_match"], "reloaded timestep count differs")
    _require(save["parameters_match"], "reloaded parameters differ")
    _require(save["predict_attached_on_live_model"] is False, "live model has a shadowed predict")
    _require(save["predict_attached_on_loaded_model"] is False, "loaded model has a shadowed predict")
    _require(save["validation_actions_match_live_and_loaded"], "loaded actions differ from the live model")
    _require(save["loaded_validation_actions_are_repeatable"], "loaded actions are not repeatable")
    _require(save["n_validation_actions"] == 52, "one L2 episode did not take 52 actions")

    files = report["checkpoint_files"]
    if report["algorithm"] == "dqn":
        _require(pre["observation_shape"] == [54], f"DQN observation was {pre['observation_shape']}")
        _require(counts["real_rollouts"] == 512, f"DQN rollouts were {counts['real_rollouts']}")
        _require(counts["stopped_rollouts"] == 0, "DQN collection was stopped")
        _require(counts["train_calls"] == 262, f"DQN train calls were {counts['train_calls']}")
        _require(counts["n_updates_after_learn"] == 262, f"DQN updates were {counts['n_updates_after_learn']}")
        _require(counts["optimizer_steps"] == 262, f"DQN optimizer steps were {counts['optimizer_steps']}")
        _require(report["actual_timesteps"] == 2048, "DQN did not finish at 2048")
        _require([row["milestone"] for row in files] == [512, 1024, 2048], "DQN milestone files differ")
        _require(files[0]["checkpoint_timing"] == DQN_NO_UPDATE, "first DQN checkpoint was not before learning")
        _require(files[0]["gradient_update_applied"] is False, "first DQN checkpoint applied an update")
        _require(report["live_checkpoints"][0]["n_updates"] == 0, "an update preceded the first checkpoint")
        _require(report["live_checkpoints"][0]["parameter_digest"] == report["initial_parameter_digest"], "weights changed before learning")
        for saved, live in zip(files[1:], report["live_checkpoints"][1:], strict=True):
            _require(saved["checkpoint_timing"] == DQN_AFTER_UPDATE, "later DQN checkpoint timing is wrong")
            _require(saved["gradient_update_applied"] is True, "later DQN checkpoint missed the update")
            _require(live["n_updates"] > 0, "later DQN checkpoint saw no updates")
            _require(live["parameter_digest"] != report["initial_parameter_digest"], "DQN weights did not change")
        for live in report["live_checkpoints"]:
            remaining = 1.0 - live["actual_timesteps"] / horizon
            _require(
                abs(live["progress_remaining"] - remaining) < 1e-12,
                "progress remaining does not use the declared horizon",
            )
            _require(live["exploration_matches_declared_horizon"], "epsilon did not follow the declared horizon")
            if live["actual_timesteps"] / horizon <= 0.3:
                _require(
                    live["exploration_rate"] != live["exploration_rate_if_horizon_were_current_step"],
                    "epsilon matched a horizon truncated at the checkpoint",
                )
        _require(report["status"] == "completed", "DQN status was not completed")
        _require(save["loaded_replay_buffer_is_empty"], "DQN zip unexpectedly restored replay contents")
    else:
        _require(pre["observation_shape"] == [18], f"PPO observation was {pre['observation_shape']}")
        for saved in files:
            _require(saved["checkpoint_timing"] == ON_POLICY_TIMING, "on-policy checkpoint was not after the update")
            _require(saved["gradient_update_applied"] is True, "on-policy checkpoint missed the update")
            _require(saved["actual_timesteps"] % 128 == 0, "checkpoint was not on a rollout boundary")
        if prune:
            _require(counts["real_rollouts"] == 2, f"pruned rollouts were {counts['real_rollouts']}")
            _require(counts["stopped_rollouts"] == 1, f"pruned stop count was {counts['stopped_rollouts']}")
            _require(counts["train_calls"] == 2, f"pruned train calls were {counts['train_calls']}")
            _require(counts["n_updates_after_learn"] == 20, f"pruned epochs were {counts['n_updates_after_learn']}")
            _require(counts["optimizer_steps"] == 40, f"pruned optimizer steps were {counts['optimizer_steps']}")
            _require(report["actual_timesteps"] == 256, "pruned trial did not stop at 256")
            _require(report["pruned_at_milestone"] == 256, "prune milestone was not 256")
            _require([row["milestone"] for row in files] == [128, 256], "pruned checkpoints were not 128 and 256")
            _require(report["status"] == "pruned", "pruned status was not pruned")
            _require(report["live_checkpoints"][-1]["n_updates"] == counts["n_updates_after_learn"], "an update ran after pruning")
        else:
            _require(counts["real_rollouts"] == 4, f"rollouts were {counts['real_rollouts']}")
            _require(counts["stopped_rollouts"] == 0, "a completed trial stopped early")
            _require(counts["train_calls"] == 4, f"train calls were {counts['train_calls']}")
            _require(counts["n_updates_after_learn"] == 40, f"epochs were {counts['n_updates_after_learn']}")
            _require(counts["optimizer_steps"] == 80, f"optimizer steps were {counts['optimizer_steps']}")
            _require(report["actual_timesteps"] == 512, "completed on-policy trial did not finish at 512")
            _require([row["milestone"] for row in files] == [128, 256, 512], "on-policy milestones differ")
            _require(report["status"] == "completed", "on-policy status was not completed")
            _require(report["pruned_at_milestone"] is None, "a completed trial recorded a prune")
        if report["algorithm"] == "ppo_recurrent":
            chain = save["two_episode_trace"]
            _require(chain["n_decisions"] == 104, "two episodes were not 104 decisions")
            _require(chain["episode_start_indices"] == [0, 52], "recurrent state did not reset per episode")
            _require(chain["state_carried_within_episode"], "recurrent state broke inside an episode")
            _require(chain["state_reset_at_episode_start"], "a new episode inherited the previous state")
            _require(chain["week_boundary_is_not_episode_start"], "a week boundary reset the episode")
            one = report["live_checkpoints"][0]
            _require(one["objective_name"] == "mean_terminal_wealth", "L2 objective was not terminal wealth")
            _require(save["loaded_hidden_size"] == 64, "hidden size changed")
            _require(save["loaded_shared_lstm"] is False, "LSTM sharing changed")
            _require(save["loaded_enable_critic_lstm"] is True, "critic LSTM changed")
            _require(
                [row["real_rollouts"] for row in report["live_checkpoints"]] == [1, 2, 4],
                "a rollout did not finish after an intermediate evaluation",
            )
            for live in report["live_checkpoints"]:
                _require(live["lstm_type"] == "RNNStates", f"restored state type was {live['lstm_type']}")
                _require(live["lstm_has_pi"] and live["lstm_has_vf"], "pi or vf was missing after evaluation")
                _require(live["isolation"]["lstm"], "recurrent tensors changed during evaluation")
                _require(live["isolation"]["rollout"], "rollout contents changed during evaluation")


def _reject_duplicate(existing: TrialConfig) -> None:
    called = {"learn": False}

    def learn(model, total, callback):
        del model, total, callback
        called["learn"] = True
        raise AssertionError("duplicate trial reached learn")

    try:
        TrialRunner(existing).run(learn=learn)
    except FileExistsError as exc:
        if called["learn"]:
            raise RuntimeError("duplicate directory was entered after learn started") from exc
        if "not restarted" not in str(exc):
            raise RuntimeError(f"duplicate rejection did not name the existing trial: {exc}") from exc
        return
    raise RuntimeError("duplicate output directory was accepted")


def main() -> None:
    names = ("ppo_recurrent_complete", "ppo_pruned")
    previous = ROOT.parent / "phase3_trial_runner_l2_20261212"
    if any((ROOT / name).exists() for name in names):
        raise SystemExit("a phase 3b trial directory already exists; refusing to overwrite it")
    if not (previous / "ppo_recurrent_complete" / "trial_status.json").exists():
        raise SystemExit("the failed recurrent trial directory is missing")
    if TRAINING_BUDGET != 1024:
        raise SystemExit("the authorized declared budget is 1024 steps")
    trials = [
        ("ppo_recurrent_complete", "ppo_recurrent", [128, 256, 512], False),
        ("ppo_pruned", "ppo", [128, 256, 512], True),
    ]
    finished = []
    try:
        for name, algorithm, milestones, prune in trials:
            print(f"starting {name}", flush=True)
            finished.append(_run_one(name, algorithm, milestones, prune))
            print(
                f"finished {name} status={finished[-1]['status']} "
                f"steps={finished[-1]['actual_timesteps']} "
                f"wall={finished[-1]['wall_seconds']:.2f}s",
                flush=True,
            )
    except Exception:
        write_json(
            ROOT / "smoke_failure.json",
            {
                "finished": [row["trial"] for row in finished],
                "traceback": traceback.format_exc(),
            },
        )
        raise
    write_json(
        ROOT / "smoke_summary.json",
        {
            "declared_training_steps": TRAINING_BUDGET,
            "actual_training_steps": sum(row["actual_timesteps"] for row in finished),
            "trials": [_public(row) for row in finished],
        },
    )


if __name__ == "__main__":
    main()
