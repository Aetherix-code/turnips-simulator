"""Deterministic validation scoring for a trial.

The evaluation environment is separate from the training environment. Random
state, replay and rollout cursors, and recurrent training state are restored
before control returns to training.
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from turnip.agents.dqn import DQNPolicy
from turnip.agents.ppo import PPOPolicy, action_probabilities
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    predict_current_policy,
    sunday_probabilities,
)
from turnip.agents.trial_config import require_validation_split, validation_slice
from turnip.env import TurnipEnv
from turnip.eval_sets import EvalSet
from turnip.metrics import aggregate_episodes, summarize_episodes, summarize_weeks
from turnip.rollout import run_policy

OBJECTIVE = {
    "L1": "mean_weekly_trading_profit",
    "L2": "mean_terminal_wealth",
}


class _SundayTap:
    """Record Sunday decisions without changing the wrapped policy."""

    def __init__(self, policy, sundays: list[dict[str, Any]]) -> None:
        self.policy = policy
        self.sundays = sundays
        self._first = True

    def reset(self, info: Mapping[str, object]) -> None:
        self.policy.reset(info)
        self._first = True

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        action = int(self.policy.act(obs, info))
        state = info.get("state")
        phase = int(state["phase"]) if isinstance(state, Mapping) and "phase" in state else None
        if phase == 0:
            self.sundays.append(
                {
                    "episode_start": self._first,
                    "observation": np.array(obs, copy=True),
                    "action": action,
                }
            )
        self._first = False
        return action


def _clone_tree(value):
    """Copy nested state. Named tuples such as ``RNNStates`` keep their class."""
    if value is None:
        return None
    if isinstance(value, tuple):
        cloned = tuple(_clone_tree(part) for part in value)
        if type(value) is tuple:
            return cloned
        return type(value)(*cloned)
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return value


def preserve_training_state(model, fn: Callable[[], Any]) -> Any:
    """Run ``fn`` and restore training RNGs and buffer cursors."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    policy = getattr(model, "policy", None)
    training = bool(policy.training) if policy is not None and hasattr(policy, "training") else None
    replay = getattr(model, "replay_buffer", None)
    rollout = getattr(model, "rollout_buffer", None)
    replay_pos = getattr(replay, "pos", None)
    replay_full = getattr(replay, "full", None)
    rollout_pos = getattr(rollout, "pos", None)
    lstm = _clone_tree(getattr(model, "_last_lstm_states", None))
    episode_starts = _clone_tree(getattr(model, "_last_episode_starts", None))
    try:
        if policy is not None and hasattr(policy, "set_training_mode"):
            policy.set_training_mode(False)
        return fn()
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if policy is not None and training is not None:
            if hasattr(policy, "set_training_mode"):
                policy.set_training_mode(training)
            else:
                policy.training = training
        if replay is not None and replay_pos is not None:
            replay.pos = replay_pos
            replay.full = replay_full
        if rollout is not None and rollout_pos is not None:
            rollout.pos = rollout_pos
        if lstm is not None:
            model._last_lstm_states = lstm
        if episode_starts is not None:
            model._last_episode_starts = episode_starts


def _purchase_fraction(frame) -> float:
    starts = frame["wealth_start"].to_numpy(dtype=np.float64)
    spent = frame["spent"].to_numpy(dtype=np.float64)
    fractions = np.divide(spent, starts, out=np.zeros_like(spent), where=starts != 0)
    return float(np.mean(fractions)) if fractions.size else float("nan")


def _diagnostics(model, algorithm: str, sundays: list[dict[str, Any]], trace: list) -> dict[str, Any]:
    counts = np.bincount([int(row["action"]) for row in sundays], minlength=5)
    diagnostics: dict[str, Any] = {
        "sunday_actions": [int(count) for count in counts[:5]],
        "n_sunday_decisions": int(sum(counts[:5])),
    }
    if not sundays:
        return diagnostics
    observations = np.stack([row["observation"] for row in sundays])
    if algorithm == "ppo":
        probabilities = action_probabilities(model, observations)
        diagnostics["mean_sunday_probabilities"] = probabilities.mean(axis=0).tolist()
    elif algorithm == "dqn":
        tensor, _vectorized = model.policy.obs_to_tensor(observations)
        with torch.no_grad():
            values = model.q_net(tensor)
        diagnostics["mean_sunday_q"] = values.detach().cpu().numpy().mean(axis=0).tolist()
    elif algorithm == "ppo_recurrent":
        starts = [row["observation"] for row in sundays if row["episode_start"]]
        if starts:
            probabilities = sunday_probabilities(model, np.stack(starts))
            diagnostics["mean_episode_start_probabilities"] = probabilities.mean(axis=0).tolist()
        starts_taken = sum(bool(np.asarray(row["episode_start"]).reshape(-1)[0]) for row in trace)
        diagnostics["episode_start_decisions"] = int(starts_taken)
        diagnostics["continued_decisions"] = int(len(trace) - starts_taken)
        diagnostics["predict_uses_current_policy"] = predict_current_policy.__name__
    return diagnostics


def _score_frame(frame, *, level: str) -> dict[str, Any]:
    if level == "L1":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            summary = summarize_weeks(frame, n_boot=0)
        profit = frame["profit"].to_numpy(dtype=np.float64)
        objective = float(summary["mean_profit_bells"])
        return {
            "objective_name": OBJECTIVE["L1"],
            "objective": objective,
            "mean": objective,
            "median": float(np.median(profit)) if profit.size else float("nan"),
            "sd": float(summary["sd_profit_bells"]),
            "losing_share": float(summary["losing_share"]),
            "cvar5": float(summary["cvar5_bells"]),
            "purchase_frequency": float((frame["bought"].to_numpy() > 0).mean()),
            "purchase_fraction": _purchase_fraction(frame),
            "mean_spoiled": float(frame["spoiled"].to_numpy(dtype=np.float64).mean()),
            "n_episodes": int(frame["episode"].nunique()) if len(frame) else 0,
            "n_weeks": int(len(frame)),
        }
    episodes = aggregate_episodes(frame, n_weeks=4)
    summary = summarize_episodes(episodes)
    return {
        "objective_name": OBJECTIVE["L2"],
        "objective": float(summary["mean_terminal_wealth"]),
        "mean": float(summary["mean_terminal_wealth"]),
        "median": float(summary["median_terminal_wealth"]),
        "sd": float(summary["sd_terminal_wealth"]),
        "losing_share": float(summary["losing_episode_share"]),
        "cvar5": float(summary["cvar5_terminal_wealth"]),
        "purchase_frequency": float(summary["mean_purchase_frequency"]),
        "purchase_fraction": float(summary["mean_purchase_fraction"]),
        "mean_spoiled": float(summary["mean_spoiled"]),
        "mean_trading_profit": float(summary["mean_trading_profit"]),
        "n_episodes": int(summary["n_episodes"]),
        "n_weeks": int(len(frame)),
    }


def evaluate_validation(
    model,
    env: TurnipEnv,
    *,
    algorithm: str,
    level: str,
    n_episodes: int,
    offset: int,
    eval_set: EvalSet | None = None,
) -> dict[str, Any]:
    """Score ``model`` on a validation slice. Untrained weights are not a result."""
    require_validation_split("validation")
    if algorithm == "ppo_recurrent":
        assert_predict_integrity(model)
    scenario = eval_set if eval_set is not None else validation_slice(level, n_episodes, offset)

    def _run() -> dict[str, Any]:
        sundays: list[dict[str, Any]] = []
        trace: list = []

        def factory():
            if algorithm == "ppo":
                policy = PPOPolicy(model)
            elif algorithm == "dqn":
                policy = DQNPolicy(model)
            elif algorithm == "ppo_recurrent":
                policy = RecurrentPPOPolicy(model, trace=trace)
            else:
                raise ValueError(f"unknown algorithm {algorithm!r}")
            return _SundayTap(policy, sundays)

        frame = run_policy(env, factory, scenario, policy_name=algorithm)
        frame = frame.copy()
        frame["episode"] = frame["episode"] + offset
        metrics = _score_frame(frame, level=level)
        metrics.update(
            {
                "algorithm": algorithm,
                "level": level,
                "split": "validation",
                "scenario_seed": int(scenario.seed),
                "validation_offset": offset,
                "scenario_name": scenario.name,
                "episode_ids": list(range(offset, offset + scenario.n_episodes)),
                "diagnostics": _diagnostics(model, algorithm, sundays, trace),
            }
        )
        return metrics

    return preserve_training_state(model, _run)
