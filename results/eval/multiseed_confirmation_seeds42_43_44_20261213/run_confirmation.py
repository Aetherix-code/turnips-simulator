"""Multi-seed confirmation for the six frozen candidates on seeds 42, 43, and 44.

Valid saved models are reused. Missing candidate-by-seed runs are trained
sequentially. A failed training run is recorded and is not restarted.
"""

from __future__ import annotations

import math
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import DQN, PPO

from turnip.agents.curriculum import load_pretrained
from turnip.agents.dqn import DQNPolicy, build_dqn
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.dqn_curriculum import (
    finetune_unrestricted,
)
from turnip.agents.dqn_curriculum import (
    load_for_transfer as load_dqn_for_transfer,
)
from turnip.agents.dqn_curriculum import (
    make_selling_env as make_dqn_selling_env,
)
from turnip.agents.dqn_curriculum import (
    optimizer_signature as dqn_optimizer_signature,
)
from turnip.agents.dqn_curriculum import (
    states_equal as dqn_states_equal,
)
from turnip.agents.hyperparams import (
    DQNHyperparams,
    PPOHyperparams,
    RecurrentPPOHyperparams,
)
from turnip.agents.ppo import PPOPolicy, build_ppo
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.agents.ppo_recurrent_curriculum import (
    load_for_transfer as load_recurrent_for_transfer,
)
from turnip.agents.ppo_recurrent_curriculum import (
    optimizer_matches,
    policy_matches,
    prepare_continuation,
)
from turnip.agents.selling_only import make_selling_env as make_ppo_selling_env
from turnip.agents.selling_only import rollout
from turnip.agents.trial_config import (
    TrialConfig,
    read_json,
    validation_slice,
    write_json,
)
from turnip.agents.trial_runner import TrialRunner
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, cvar, paired_episode_difference
from turnip.rollout import run_policy

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parent
FAILURE = ROOT / "confirmation_failure.json"
L1_EVAL = REPO / "results" / "eval" / "l1_preliminary_unified_20261212"
L2_DQN = (
    REPO
    / "results"
    / "eval"
    / "l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212"
    / "lr-3e-4"
)
L2_PPO = (
    REPO
    / "results"
    / "eval"
    / "l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212"
    / "ent-0p05"
)
L2_RNN = REPO / "results" / "eval" / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
UNIFIED = (
    REPO
    / "results"
    / "eval"
    / "l2_unified_preliminary_validation_100ep_20261212"
    / "unified_episodes.csv"
)
MODELS = REPO / "results" / "models"
STAGE = 100_000
DIRECT = 200_000
SEEDS = (42, 43, 44)


def _ppo_budget(requested: int, n_steps: int = 128) -> int:
    return int(math.ceil(requested / n_steps) * n_steps)


def _slots() -> list[dict[str, Any]]:
    rows = []
    l1_sources = {
        ("dqn", 42): (
            MODELS / "dqn_l1_hist_curriculum_100k.zip",
            MODELS / "dqn_l1_hist_sellonly_100k.zip",
            L1_EVAL / "weeks_dqn_curriculum.csv",
        ),
        ("ppo", 42): (
            MODELS / "ppo_l1_curriculum_100k.zip",
            MODELS / "ppo_l1_sellonly_100k.zip",
            L1_EVAL / "weeks_ppo_curriculum.csv",
        ),
        ("ppo", 43): (
            MODELS / "ppo_l1_curriculum_100k_seed43.zip",
            MODELS / "ppo_l1_sellonly_100k_seed43.zip",
            None,
        ),
        ("ppo", 44): (
            MODELS / "ppo_l1_curriculum_100k_seed44.zip",
            MODELS / "ppo_l1_sellonly_100k_seed44.zip",
            None,
        ),
        ("ppo_recurrent", 42): (
            MODELS / "_keep_first_run" / "ppo_l1_recurrent_curriculum_100k.zip",
            MODELS / "_keep_first_run" / "ppo_l1_recurrent_sellonly_100k.zip",
            L1_EVAL / "weeks_recurrent_ppo_curriculum.csv",
        ),
    }
    for algorithm in ("dqn", "ppo", "ppo_recurrent"):
        for seed in SEEDS:
            source = l1_sources.get((algorithm, seed), (None, None, None))
            rows.append(
                {
                    "slot": f"l1_{algorithm}_seed{seed}",
                    "level": "L1",
                    "algorithm": algorithm,
                    "seed": seed,
                    "training_mode": "curriculum",
                    "source_model": source[0],
                    "source_seller": source[1],
                    "source_episodes": source[2],
                }
            )
    l2_sources = {
        ("dqn", 42): (L2_DQN / "model.zip", L2_DQN / "episodes_final.csv"),
        ("ppo", 42): (L2_PPO / "model.zip", L2_PPO / "episodes_final.csv"),
        ("ppo_recurrent", 42): (
            L2_RNN / "ppo_l2_recurrent_direct_200k_seed42.zip",
            L2_RNN / "episodes_final.csv",
        ),
    }
    for algorithm in ("dqn", "ppo", "ppo_recurrent"):
        for seed in SEEDS:
            source = l2_sources.get((algorithm, seed), (None, None))
            rows.append(
                {
                    "slot": f"l2_{algorithm}_seed{seed}",
                    "level": "L2",
                    "algorithm": algorithm,
                    "seed": seed,
                    "training_mode": "direct",
                    "source_model": source[0],
                    "source_seller": None,
                    "source_episodes": source[1],
                }
            )
    return rows


def _frozen() -> dict[str, Any]:
    l1_dqn = DQNHyperparams().to_dict()
    l1_ppo = PPOHyperparams().to_dict()
    l1_rnn = RecurrentPPOHyperparams().to_dict()
    l2_dqn = DQNHyperparams.from_mapping(
        {"learning_rate": 0.0003, "exploration_fraction": 0.3}
    ).to_dict()
    l2_ppo = PPOHyperparams.from_mapping({"ent_coef": 0.05}).to_dict()
    l2_rnn = RecurrentPPOHyperparams().to_dict()
    return {
        "seeds": list(SEEDS),
        "device": "cpu",
        "n_envs": 1,
        "gamma": 1.0,
        "candidates": {
            "L1": {
                "dqn": {
                    "training_mode": "curriculum",
                    "observation": "hist",
                    "observation_dimension": 41,
                    "selling_steps_requested": STAGE,
                    "finetune_steps_requested": STAGE,
                    "transfer": (
                        "DQN.load restores the online network, target network, and Adam "
                        "state. The replay buffer starts empty. finetune_unrestricted "
                        "clears it again and calls learn(reset_num_timesteps=True)."
                    ),
                    "hyperparams": l1_dqn,
                },
                "ppo": {
                    "training_mode": "curriculum",
                    "observation": "min",
                    "observation_dimension": 17,
                    "selling_steps_requested": STAGE,
                    "finetune_steps_requested": STAGE,
                    "transfer": (
                        "PPO.load restores the policy and Adam state. "
                        "Fine-tuning calls learn(reset_num_timesteps=False)."
                    ),
                    "hyperparams": l1_ppo,
                },
                "ppo_recurrent": {
                    "training_mode": "curriculum",
                    "observation": "min",
                    "observation_dimension": 17,
                    "selling_steps_requested": STAGE,
                    "finetune_steps_requested": STAGE,
                    "transfer": (
                        "load_recurrent_ppo restores both LSTMs, the MLPs, Adam, "
                        "num_timesteps, and n_updates. prepare_continuation zeros the "
                        "LSTM and sets episode_start. Fine-tuning calls "
                        "learn(reset_num_timesteps=False)."
                    ),
                    "hyperparams": l1_rnn,
                },
            },
            "L2": {
                "dqn": {
                    "training_mode": "direct",
                    "observation": "hist",
                    "observation_dimension": 54,
                    "requested_timesteps": DIRECT,
                    "learn_calls": 1,
                    "hyperparams": l2_dqn,
                },
                "ppo": {
                    "training_mode": "direct",
                    "observation": "min",
                    "observation_dimension": 18,
                    "requested_timesteps": DIRECT,
                    "learn_calls": 1,
                    "hyperparams": l2_ppo,
                },
                "ppo_recurrent": {
                    "training_mode": "direct",
                    "observation": "min",
                    "observation_dimension": 18,
                    "requested_timesteps": DIRECT,
                    "learn_calls": 1,
                    "hyperparams": l2_rnn,
                },
            },
        },
        "validation": {
            "L1": {"dataset": "validation_L1_1w", "scenario_seed": 200001, "episodes": "0-499"},
            "L2": {"dataset": "validation_L2_4w", "scenario_seed": 200004, "episodes": "0-99"},
        },
        "excluded": (
            "The direct L2 Recurrent PPO trial with ent_coef=0.05 is not a candidate. "
            "The frozen L2 recurrent candidate keeps ent_coef=0."
        ),
    }


def _close(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)


def _shape(model) -> list[int]:
    return [int(size) for size in model.observation_space.shape]


def _net(model) -> list[int]:
    net = model.policy_kwargs.get("net_arch")
    if isinstance(net, dict):
        net = net.get("pi", net.get("vf"))
    return [int(size) for size in list(net)]


def _load_family(slot: dict[str, Any], path: Path):
    algorithm = slot["algorithm"]
    level = slot["level"]
    if algorithm == "dqn":
        return DQN.load(path, env=make_dqn_env(level), device="cpu"), False
    if algorithm == "ppo":
        return PPO.load(path, env=make_ppo_env(level), device="cpu"), False
    env = make_ppo_env(level)
    raw = RecurrentPPO.load(path, env=env, device="cpu")
    shadowed = "predict" in raw.__dict__
    del raw
    loaded = load_recurrent_ppo(path, env=make_ppo_env(level))
    assert_predict_integrity(loaded)
    return loaded, shadowed


def _observe(model, shadowed: bool) -> dict[str, Any]:
    record = {
        "seed": None if model.seed is None else int(model.seed),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(getattr(model, "_n_updates", -1)),
        "gamma": float(model.gamma),
        "learning_rate": float(model.learning_rate),
        "observation_shape": _shape(model),
        "net_arch": _net(model),
        "n_envs": int(model.n_envs),
        "device": str(model.device),
        "predict_shadow_before_safe_load": shadowed,
        "predict_in_loaded_dict": "predict" in model.__dict__,
    }
    if hasattr(model, "ent_coef"):
        record["ent_coef"] = float(model.ent_coef)
        record["gae_lambda"] = float(model.gae_lambda)
        record["n_steps"] = int(model.n_steps)
        record["batch_size"] = int(model.batch_size)
        record["n_epochs"] = int(model.n_epochs)
    if hasattr(model, "exploration_fraction"):
        record["exploration_fraction"] = float(model.exploration_fraction)
        record["target_update_interval"] = int(model.target_update_interval)
        freq = model.train_freq
        record["train_freq"] = int(getattr(freq, "frequency", freq))
        record["learning_starts"] = int(model.learning_starts)
    if hasattr(model.policy, "lstm_actor"):
        record["lstm_hidden_size"] = int(model.policy.lstm_actor.hidden_size)
        record["n_lstm_layers"] = int(model.policy.lstm_actor.num_layers)
        record["enable_critic_lstm"] = getattr(model.policy, "lstm_critic", None) is not None
    return record


def _expect(slot: dict[str, Any]) -> dict[str, Any]:
    level = slot["level"]
    algorithm = slot["algorithm"]
    if level == "L1" and algorithm == "dqn":
        return {
            "num_timesteps": STAGE,
            "learning_rate": 0.0001,
            "exploration_fraction": 0.3,
            "target_update_interval": 1000,
            "observation_shape": [41],
            "net_arch": [128, 128],
            "seller_timesteps": STAGE,
        }
    if level == "L1" and algorithm == "ppo":
        return {
            "num_timesteps": _ppo_budget(STAGE) * 2,
            "n_updates": 15_640,
            "ent_coef": 0.0,
            "learning_rate": 0.0003,
            "observation_shape": [17],
            "net_arch": [64, 64],
            "seller_timesteps": _ppo_budget(STAGE),
            "seller_updates": 7_820,
        }
    if level == "L1" and algorithm == "ppo_recurrent":
        return {
            "num_timesteps": _ppo_budget(STAGE) * 2,
            "n_updates": 15_640,
            "ent_coef": 0.0,
            "learning_rate": 0.0003,
            "lstm_hidden_size": 64,
            "observation_shape": [17],
            "net_arch": [64, 64],
            "seller_timesteps": _ppo_budget(STAGE),
            "seller_updates": 7_820,
        }
    if level == "L2" and algorithm == "dqn":
        return {
            "num_timesteps": DIRECT,
            "learning_rate": 0.0003,
            "exploration_fraction": 0.3,
            "target_update_interval": 1000,
            "observation_shape": [54],
            "net_arch": [128, 128],
        }
    if level == "L2" and algorithm == "ppo":
        return {
            "num_timesteps": _ppo_budget(DIRECT),
            "n_updates": 15_630,
            "ent_coef": 0.05,
            "learning_rate": 0.0003,
            "observation_shape": [18],
            "net_arch": [64, 64],
        }
    return {
        "num_timesteps": _ppo_budget(DIRECT),
        "n_updates": 15_630,
        "ent_coef": 0.0,
        "learning_rate": 0.0003,
        "lstm_hidden_size": 64,
        "observation_shape": [18],
        "net_arch": [64, 64],
    }


def _matches(observed: dict[str, Any], expected: dict[str, Any], seed: int) -> list[str]:
    reasons = []
    if observed["seed"] != seed:
        reasons.append(f"seed {observed['seed']} != {seed}")
    if observed["gamma"] != 1.0 or observed["n_envs"] != 1 or observed["device"] != "cpu":
        reasons.append("runtime setup differs from CPU, one environment, gamma 1")
    if observed["predict_in_loaded_dict"]:
        reasons.append("predict remained attached after safe load")
    for key, value in expected.items():
        if key.startswith("seller_"):
            continue
        got = observed.get(key)
        if isinstance(value, float):
            if got is None or not _close(got, value):
                reasons.append(f"{key} {got} != {value}")
        elif got != value:
            reasons.append(f"{key} {got} != {value}")
    return reasons


def _slot_dir(slot: dict[str, Any]) -> Path:
    return ROOT / "slots" / slot["slot"]


def _done(slot: dict[str, Any]) -> bool:
    folder = _slot_dir(slot)
    return (folder / "summary.json").exists() and (folder / "episodes.csv").exists()


def _audit_one(slot: dict[str, Any]) -> dict[str, Any]:
    path = slot["source_model"]
    record = {
        "slot": slot["slot"],
        "level": slot["level"],
        "algorithm": slot["algorithm"],
        "seed": slot["seed"],
        "training_mode": slot["training_mode"],
        "source_model": None if path is None else str(path),
        "source_episodes": None if slot["source_episodes"] is None else str(slot["source_episodes"]),
        "model_file_exists": path is not None and Path(path).is_file(),
        "episodes_file_exists": slot["source_episodes"] is not None and Path(slot["source_episodes"]).is_file(),
    }
    if not record["model_file_exists"]:
        record["disposition"] = "missing"
        record["reasons"] = ["no saved model file"]
        return record
    model, shadowed = _load_family(slot, Path(path))
    observed = _observe(model, shadowed)
    del model
    reasons = _matches(observed, _expect(slot), slot["seed"])
    seller = slot["source_seller"]
    if seller is not None:
        if not Path(seller).is_file():
            reasons.append("seller checkpoint file is missing")
        else:
            seller_model, seller_shadow = _load_family(slot, Path(seller))
            seller_observed = _observe(seller_model, seller_shadow)
            del seller_model
            expected = _expect(slot)
            if seller_observed["num_timesteps"] != expected["seller_timesteps"]:
                reasons.append(
                    f"seller steps {seller_observed['num_timesteps']} != {expected['seller_timesteps']}"
                )
            if "seller_updates" in expected and seller_observed["n_updates"] != expected["seller_updates"]:
                reasons.append(
                    f"seller updates {seller_observed['n_updates']} != {expected['seller_updates']}"
                )
            if seller_observed["seed"] != slot["seed"]:
                reasons.append(f"seller seed {seller_observed['seed']} != {slot['seed']}")
            record["seller"] = seller_observed
            record["source_seller"] = str(seller)
    record["observed"] = observed
    if reasons:
        record["disposition"] = "invalid_not_reused"
        record["reasons"] = reasons
    elif record["episodes_file_exists"]:
        record["disposition"] = "reuse_model_and_validation"
        record["reasons"] = []
    else:
        record["disposition"] = "reuse_model_evaluate"
        record["reasons"] = []
    return record


def _audit() -> list[dict[str, Any]]:
    rows = [_audit_one(slot) for slot in _slots()]
    write_json(ROOT / "inventory.json", {"slots": rows})
    for row in rows:
        print(f"AUDIT {row['slot']} {row['disposition']}", flush=True)
        for reason in row["reasons"]:
            print(f"  {reason}", flush=True)
    return rows


def _l1_metrics(frame: pd.DataFrame, actions: np.ndarray) -> dict[str, Any]:
    profit = frame["profit"].to_numpy(dtype=np.float64)
    sunday = actions[:, 0]
    counts = np.bincount(sunday, minlength=5)
    return {
        "n_episodes": int(frame["episode"].nunique()),
        "mean_weekly_profit": float(profit.mean()),
        "median_weekly_profit": float(np.median(profit)),
        "sd_weekly_profit_within_scenarios": float(profit.std(ddof=1)),
        "losing_episode_share": float((profit < 0).mean()),
        "cvar5": float(cvar(profit, alpha=0.05)),
        "purchase_frequency": float((frame["bought"].to_numpy() > 0).mean()),
        "purchase_fraction": float(np.mean(sunday / 4.0)),
        "mean_spoiled": float(frame["spoiled"].to_numpy(dtype=np.float64).mean()),
        "sunday_actions": [int(count) for count in counts[:5]],
        "learned_to_purchase": bool((frame["bought"].to_numpy() > 0).any()),
    }


def _l2_metrics(episodes: pd.DataFrame) -> dict[str, Any]:
    wealth = episodes["terminal_wealth"].to_numpy(dtype=np.float64)
    profit = episodes["trading_profit"].to_numpy(dtype=np.float64)
    frequency = episodes["n_purchase_weeks"].to_numpy(dtype=np.float64) / episodes["n_weeks"].to_numpy(
        dtype=np.float64
    )
    return {
        "n_episodes": int(len(episodes)),
        "mean_terminal_wealth": float(wealth.mean()),
        "median_terminal_wealth": float(np.median(wealth)),
        "sd_terminal_wealth_within_scenarios": float(wealth.std(ddof=1)),
        "mean_trading_profit": float(profit.mean()),
        "losing_episode_share": float((profit < 0).mean()),
        "cvar5": float(cvar(wealth, alpha=0.05)),
        "purchase_frequency": float(frequency.mean()),
        "purchase_fraction": float(episodes["average_purchase_fraction"].mean()),
        "mean_spoiled": float(episodes["total_spoiled"].to_numpy(dtype=np.float64).mean()),
        "learned_to_purchase": bool((episodes["n_purchase_weeks"].to_numpy() > 0).any()),
    }


def _eval_l1(slot: dict[str, Any], model) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    scenario = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    if scenario.name != "validation_L1_1w" or int(scenario.seed) != 200001:
        raise RuntimeError(f"L1 validation slice changed: {scenario.describe()}")
    env = make_dqn_env("L1") if slot["algorithm"] == "dqn" else make_ppo_env("L1")

    def factory():
        if slot["algorithm"] == "dqn":
            return DQNPolicy(model)
        if slot["algorithm"] == "ppo":
            return PPOPolicy(model)
        return RecurrentPPOPolicy(model)

    frame, actions = rollout(env, factory, scenario, slot["slot"])
    metrics = _l1_metrics(frame, actions)
    metrics.update(
        {
            "dataset": scenario.name,
            "scenario_seed": int(scenario.seed),
            "episode_ids": [int(episode) for episode in sorted(frame["episode"].unique())],
        }
    )
    return frame, actions, metrics


def _eval_l2(slot: dict[str, Any], model) -> tuple[pd.DataFrame, list[int], dict[str, Any]]:
    scenario = validation_slice("L2", 100, 0)
    if (
        int(scenario.seed) != 200004
        or scenario.n_episodes != 100
        or scenario.n_weeks != 4
        or not scenario.name.startswith("validation_L2_4w")
    ):
        raise RuntimeError(f"L2 validation slice changed: {scenario.name} seed={scenario.seed}")
    env = make_dqn_env("L2") if slot["algorithm"] == "dqn" else make_ppo_env("L2")
    actions: list[int] = []

    class _Tap:
        def __init__(self, policy) -> None:
            self.policy = policy

        def reset(self, info) -> None:
            self.policy.reset(info)

        def act(self, obs, info) -> int:
            action = int(self.policy.act(obs, info))
            actions.append(action)
            return action

    def factory():
        if slot["algorithm"] == "dqn":
            policy = DQNPolicy(model)
        elif slot["algorithm"] == "ppo":
            policy = PPOPolicy(model)
        else:
            policy = RecurrentPPOPolicy(model)
        return _Tap(policy)

    frame = run_policy(env, factory, scenario, policy_name=slot["slot"])
    episodes = aggregate_episodes(frame, n_weeks=4)
    metrics = _l2_metrics(episodes)
    action_array = np.asarray(actions, dtype=int)
    if action_array.size != 100 * 52:
        raise RuntimeError(f"L2 validation produced {action_array.size} actions")
    sunday = action_array.reshape(100, 52)[:, [0, 13, 26, 39]]
    counts = np.bincount(sunday.reshape(-1), minlength=5)
    metrics["sunday_actions"] = [int(count) for count in counts[:5]]
    metrics.update(
        {
            "dataset": "validation_L2_4w",
            "scenario_seed": int(scenario.seed),
            "episode_ids": [int(episode) for episode in sorted(episodes["episode"].unique())],
        }
    )
    return episodes, actions, metrics


def _parameters(model) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.policy.state_dict().items()}


def _same_parameters(left, right) -> bool:
    a = _parameters(left)
    b = _parameters(right)
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def _load_final(slot: dict[str, Any], path: Path):
    return _load_family(slot, path)[0]


def _confirm_saved(slot: dict[str, Any], model, path: Path, actions) -> dict[str, Any]:
    loaded = _load_final(slot, path)
    if slot["level"] == "L1":
        _frame, loaded_actions, _metrics = _eval_l1(slot, loaded)
        match = np.array_equal(loaded_actions, actions)
        n_actions = int(actions.size)
    else:
        _episodes, loaded_actions, _metrics = _eval_l2(slot, loaded)
        match = loaded_actions == actions
        n_actions = len(actions)
    return {
        "path": str(path),
        "parameters_match": _same_parameters(model, loaded),
        "timesteps_match": int(loaded.num_timesteps) == int(model.num_timesteps),
        "validation_actions_match": bool(match),
        "n_validation_actions": n_actions,
        "predict_attached_on_loaded_model": "predict" in loaded.__dict__,
        "loaded_num_timesteps": int(loaded.num_timesteps),
    }


def _check_episode_ids(metrics: dict[str, Any], level: str) -> None:
    expected = list(range(500 if level == "L1" else 100))
    if metrics["episode_ids"] != expected:
        raise RuntimeError(f"validation episodes were {metrics['episode_ids'][:3]}...")
    if level == "L1" and metrics["scenario_seed"] != 200001:
        raise RuntimeError("L1 scenario seed changed")
    if level == "L2" and metrics["scenario_seed"] != 200004:
        raise RuntimeError("L2 scenario seed changed")


def _write_eval(slot: dict[str, Any], frame: pd.DataFrame, metrics: dict[str, Any], provenance: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "episodes.csv", index=False)
    _check_episode_ids(metrics, slot["level"])
    payload = {
        "slot": slot["slot"],
        "level": slot["level"],
        "algorithm": slot["algorithm"],
        "seed": slot["seed"],
        "training_mode": slot["training_mode"],
        "reused_model": provenance.get("reused_model", False),
        "model_path": provenance["model_path"],
        **{key: value for key, value in metrics.items() if key != "episode_ids"},
        "episode_span": [metrics["episode_ids"][0], metrics["episode_ids"][-1]],
    }
    write_json(folder / "summary.json", payload)


def _evaluate_path(slot: dict[str, Any], path: Path, *, reused: bool) -> None:
    model, shadowed = _load_family(slot, path)
    if slot["algorithm"] == "ppo_recurrent":
        assert_predict_integrity(model)
    started = time.perf_counter()
    if slot["level"] == "L1":
        frame, _actions, metrics = _eval_l1(slot, model)
        column = "profit"
    else:
        frame, _actions, metrics = _eval_l2(slot, model)
        column = "terminal_wealth"
    metrics["evaluation_seconds"] = time.perf_counter() - started
    source = slot["source_episodes"]
    if source is not None and Path(source).is_file():
        saved = pd.read_csv(source)
        saved_values = saved.sort_values("episode")[column].to_numpy()
        fresh_values = frame.sort_values("episode")[column].to_numpy()
        if saved_values.shape != fresh_values.shape or not np.array_equal(saved_values, fresh_values):
            raise RuntimeError(f"{slot['slot']} reloaded validation does not match the saved episodes")
        frame = saved
        metrics["validation_source"] = str(source)
        metrics["validation_reproduced_from_saved_model"] = True
    else:
        metrics["validation_source"] = "evaluated_for_confirmation"
        metrics["validation_reproduced_from_saved_model"] = False
    metrics["predict_shadow_before_safe_load"] = shadowed
    _write_eval(
        slot,
        frame,
        metrics,
        {"reused_model": reused, "model_path": str(path)},
    )
    write_json(
        _slot_dir(slot) / "integrity.json",
        {
            "kind": "reused_model_reload",
            "model_path": str(path),
            "predict_shadow_before_safe_load": shadowed,
            "predict_attached_after_safe_load": "predict" in model.__dict__,
            "validation_matches_saved_file": source is not None,
            "num_timesteps": int(model.num_timesteps),
        },
    )
    print(
        f"EVAL {slot['slot']} profit_or_wealth="
        f"{metrics.get('mean_weekly_profit', metrics.get('mean_terminal_wealth'))}",
        flush=True,
    )


def _save_new(slot: dict[str, Any], model, path: Path, actions, runtime: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    folder.mkdir(parents=True, exist_ok=True)
    if slot["algorithm"] == "ppo_recurrent":
        assert_predict_integrity(model)
        save_recurrent_ppo(model, path)
    else:
        model.save(path)
    if slot["level"] == "L1":
        frame, _actions, metrics = _eval_l1(slot, model)
    else:
        frame, _actions, metrics = _eval_l2(slot, model)
    integrity = _confirm_saved(slot, model, path, actions if slot["level"] == "L2" else _actions)
    if not (
        integrity["parameters_match"]
        and integrity["timesteps_match"]
        and integrity["validation_actions_match"]
        and integrity["predict_attached_on_loaded_model"] is False
    ):
        raise RuntimeError(f"save-load mismatch for {slot['slot']}: {integrity}")
    metrics["validation_source"] = "trained_for_confirmation"
    metrics["validation_reproduced_from_saved_model"] = False
    _write_eval(slot, frame, metrics, {"reused_model": False, "model_path": str(path)})
    write_json(folder / "integrity.json", integrity)
    write_json(folder / "runtime.json", runtime)
    print(f"SAVED {slot['slot']} steps={runtime.get('actual_timesteps')}", flush=True)


def _train_l1_dqn(slot: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    folder.mkdir(parents=True, exist_ok=True)
    seller_path = folder / "seller.zip"
    final_path = folder / "model.zip"
    runtime: dict[str, Any] = {"requested_selling_steps": STAGE, "requested_finetune_steps": STAGE}
    if not seller_path.exists():
        seller = build_dqn(make_dqn_selling_env(), seed=slot["seed"])
        started = time.perf_counter()
        seller.learn(total_timesteps=STAGE, progress_bar=False, reset_num_timesteps=True)
        runtime["selling_seconds"] = time.perf_counter() - started
        runtime["selling_timesteps"] = int(seller.num_timesteps)
        runtime["selling_updates"] = int(seller._n_updates)
        seller.save(seller_path)
        write_json(folder / "stage_selling.json", runtime)
        print(f"SELLER {slot['slot']} steps={runtime['selling_timesteps']}", flush=True)
    else:
        runtime.update(read_json(folder / "stage_selling.json"))
    seller = DQN.load(seller_path, device="cpu")
    loaded = load_dqn_for_transfer(seller_path, make_dqn_env("L1"))
    if not (
        dqn_states_equal(loaded.q_net, seller.q_net)
        and dqn_states_equal(loaded.q_net_target, seller.q_net_target)
        and dqn_optimizer_signature(loaded) == dqn_optimizer_signature(seller)
        and int(loaded.replay_buffer.size()) == 0
        and int(loaded.seed) == slot["seed"]
    ):
        raise RuntimeError(f"{slot['slot']} DQN transfer did not keep the seller")
    started = time.perf_counter()
    finetune_unrestricted(loaded, STAGE, callback=None)
    runtime["finetune_seconds"] = time.perf_counter() - started
    runtime["actual_timesteps"] = int(loaded.num_timesteps)
    runtime["n_updates"] = int(loaded._n_updates)
    if int(loaded.num_timesteps) != STAGE:
        raise RuntimeError(f"{slot['slot']} fine-tune ended at {loaded.num_timesteps}")
    _frame, actions, _metrics = _eval_l1(slot, loaded)
    _save_new(slot, loaded, final_path, actions, runtime)


def _train_l1_ppo(slot: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    folder.mkdir(parents=True, exist_ok=True)
    seller_path = folder / "seller.zip"
    final_path = folder / "model.zip"
    runtime: dict[str, Any] = {"requested_selling_steps": STAGE, "requested_finetune_steps": STAGE}
    if not seller_path.exists():
        seller = build_ppo(make_ppo_selling_env(), seed=slot["seed"], ent_coef=0.0)
        started = time.perf_counter()
        seller.learn(total_timesteps=STAGE, progress_bar=False, reset_num_timesteps=True)
        runtime["selling_seconds"] = time.perf_counter() - started
        runtime["selling_timesteps"] = int(seller.num_timesteps)
        runtime["selling_updates"] = int(seller._n_updates)
        seller.save(seller_path)
        write_json(folder / "stage_selling.json", runtime)
        print(f"SELLER {slot['slot']} steps={runtime['selling_timesteps']}", flush=True)
    else:
        runtime.update(read_json(folder / "stage_selling.json"))
    model = load_pretrained(seller_path, make_ppo_env("L1"))
    seller_steps = int(read_json(folder / "stage_selling.json")["selling_timesteps"])
    if int(model.num_timesteps) != seller_steps or int(model.seed) != slot["seed"]:
        raise RuntimeError(f"{slot['slot']} PPO transfer did not keep the seller")
    started = time.perf_counter()
    model.learn(total_timesteps=STAGE, progress_bar=False, reset_num_timesteps=False)
    runtime["finetune_seconds"] = time.perf_counter() - started
    runtime["actual_timesteps"] = int(model.num_timesteps)
    runtime["n_updates"] = int(model._n_updates)
    if int(model.num_timesteps) != seller_steps + _ppo_budget(STAGE):
        raise RuntimeError(f"{slot['slot']} fine-tune ended at {model.num_timesteps}")
    _frame, actions, _metrics = _eval_l1(slot, model)
    _save_new(slot, model, final_path, actions, runtime)


def _train_l1_recurrent(slot: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    folder.mkdir(parents=True, exist_ok=True)
    seller_path = folder / "seller.zip"
    final_path = folder / "model.zip"
    runtime: dict[str, Any] = {"requested_selling_steps": STAGE, "requested_finetune_steps": STAGE}
    if not seller_path.exists():
        seller = build_recurrent_ppo(make_ppo_selling_env(), seed=slot["seed"], ent_coef=0.0)
        started = time.perf_counter()
        seller.learn(total_timesteps=STAGE, progress_bar=False, reset_num_timesteps=True)
        runtime["selling_seconds"] = time.perf_counter() - started
        runtime["selling_timesteps"] = int(seller.num_timesteps)
        runtime["selling_updates"] = int(seller._n_updates)
        assert_predict_integrity(seller)
        save_recurrent_ppo(seller, seller_path)
        write_json(folder / "stage_selling.json", runtime)
        print(f"SELLER {slot['slot']} steps={runtime['selling_timesteps']}", flush=True)
        del seller
    else:
        runtime.update(read_json(folder / "stage_selling.json"))
    seller = load_recurrent_ppo(seller_path, env=make_ppo_selling_env())
    loaded = load_recurrent_for_transfer(seller_path, make_ppo_env("L1"))
    if not (
        policy_matches(loaded, seller)
        and optimizer_matches(loaded, seller)
        and int(loaded.num_timesteps) == int(seller.num_timesteps)
        and int(loaded._n_updates) == int(seller._n_updates)
        and int(loaded.seed) == slot["seed"]
    ):
        raise RuntimeError(f"{slot['slot']} recurrent transfer did not keep the seller")
    prepare_continuation(loaded)
    started = time.perf_counter()
    loaded.learn(total_timesteps=STAGE, progress_bar=False, reset_num_timesteps=False)
    runtime["finetune_seconds"] = time.perf_counter() - started
    runtime["actual_timesteps"] = int(loaded.num_timesteps)
    runtime["n_updates"] = int(loaded._n_updates)
    seller_steps = int(read_json(folder / "stage_selling.json")["selling_timesteps"])
    if int(loaded.num_timesteps) != seller_steps + _ppo_budget(STAGE):
        raise RuntimeError(f"{slot['slot']} fine-tune ended at {loaded.num_timesteps}")
    _frame, actions, _metrics = _eval_l1(slot, loaded)
    _save_new(slot, loaded, final_path, actions, runtime)


def _train_l2(slot: dict[str, Any]) -> None:
    folder = _slot_dir(slot)
    trial_dir = folder / "trial"
    if (trial_dir / "trial_status.json").exists():
        status = read_json(trial_dir / "trial_status.json").get("status")
        if status != "completed":
            raise RuntimeError(f"{slot['slot']} already has trial status {status}")
    else:
        hyper: dict[str, Any] = {}
        if slot["algorithm"] == "dqn":
            hyper = {"learning_rate": 0.0003, "exploration_fraction": 0.3}
        elif slot["algorithm"] == "ppo":
            hyper = {"ent_coef": 0.05}
        config = TrialConfig(
            algorithm=slot["algorithm"],
            level="L2",
            seed=slot["seed"],
            hyperparams=hyper,
            total_timesteps=DIRECT,
            milestones=[DIRECT],
            n_validation_episodes=100,
            validation_offset=0,
            trial_id=slot["slot"].replace("_", "-"),
            output_dir=trial_dir,
        )
        started = time.perf_counter()
        summary = TrialRunner(config).run()
        wall = time.perf_counter() - started
        if summary["pruned_at_milestone"] is not None or summary["actual_timesteps"] <= 0:
            raise RuntimeError(f"{slot['slot']} did not complete")
        expected_steps = DIRECT if slot["algorithm"] == "dqn" else _ppo_budget(DIRECT)
        if int(summary["actual_timesteps"]) != expected_steps:
            raise RuntimeError(f"{slot['slot']} actual steps {summary['actual_timesteps']}")
        write_json(
            folder / "runtime.json",
            {
                "requested_timesteps": DIRECT,
                "actual_timesteps": int(summary["actual_timesteps"]),
                "wall_seconds": wall,
                "runner_runtime_seconds": summary["runtime_seconds"],
                "eval_seconds": summary["eval_seconds"],
                "pruned_at_milestone": summary["pruned_at_milestone"],
            },
        )
        print(f"TRAINED {slot['slot']} steps={summary['actual_timesteps']} wall={wall:.1f}", flush=True)
    model_path = trial_dir / "model.zip"
    model = _load_final(slot, model_path)
    if slot["level"] == "L1":
        raise RuntimeError("L2 trainer received an L1 slot")
    _episodes, actions, _metrics = _eval_l2(slot, model)
    runtime = read_json(folder / "runtime.json")
    final_path = folder / "model.zip"
    if not final_path.exists():
        shutil.copyfile(model_path, final_path)
    _save_new(slot, model, final_path, actions, runtime)


def _train(slot: dict[str, Any]) -> None:
    print(f"TRAIN {slot['slot']}", flush=True)
    if slot["level"] == "L2":
        _train_l2(slot)
    elif slot["algorithm"] == "dqn":
        _train_l1_dqn(slot)
    elif slot["algorithm"] == "ppo":
        _train_l1_ppo(slot)
    else:
        _train_l1_recurrent(slot)


def _materialize(slot: dict[str, Any], audit_row: dict[str, Any]) -> None:
    if _done(slot):
        print(f"KEEP {slot['slot']}", flush=True)
        return
    disposition = audit_row["disposition"]
    if disposition == "missing":
        return
    if disposition == "invalid_not_reused":
        raise RuntimeError(f"{slot['slot']} cannot be reused: {audit_row['reasons']}")
    _evaluate_path(slot, Path(slot["source_model"]), reused=True)


def _primary(summary: dict[str, Any]) -> float:
    if summary["level"] == "L1":
        return float(summary["mean_weekly_profit"])
    return float(summary["mean_terminal_wealth"])


def _aggregate() -> None:
    summaries = []
    for slot in _slots():
        path = _slot_dir(slot) / "summary.json"
        if not path.exists():
            raise RuntimeError(f"missing summary for {slot['slot']}")
        summaries.append(read_json(path))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for summary in summaries:
        groups.setdefault((summary["level"], summary["algorithm"]), []).append(summary)
    aggregate_rows = []
    for key, rows in groups.items():
        rows = sorted(rows, key=lambda item: item["seed"])
        if [row["seed"] for row in rows] != [42, 43, 44]:
            raise RuntimeError(f"{key} does not contain seeds 42, 43, and 44")
        values = np.asarray([_primary(row) for row in rows], dtype=np.float64)
        profits = np.asarray(
            [
                row["mean_weekly_profit"] if row["level"] == "L1" else row["mean_trading_profit"]
                for row in rows
            ],
            dtype=np.float64,
        )
        aggregate_rows.append(
            {
                "level": key[0],
                "algorithm": key[1],
                "n_training_seeds": 3,
                "seeds": [42, 43, 44],
                "primary_metric": "mean_weekly_profit" if key[0] == "L1" else "mean_terminal_wealth",
                "per_seed_primary": [float(value) for value in values],
                "mean_across_seeds": float(values.mean()),
                "sample_sd_across_seeds": float(values.std(ddof=1)),
                "min_seed": float(values.min()),
                "max_seed": float(values.max()),
                "per_seed_profit": [float(value) for value in profits],
                "mean_profit_across_seeds": float(profits.mean()),
                "sample_sd_profit_across_seeds": float(profits.std(ddof=1)),
                "seeds_that_purchased": int(sum(bool(row["learned_to_purchase"]) for row in rows)),
                "purchase_frequency_per_seed": [float(row["purchase_frequency"]) for row in rows],
                "mean_purchase_frequency_across_seeds": float(
                    np.mean([row["purchase_frequency"] for row in rows])
                ),
                "losing_share_per_seed": [float(row["losing_episode_share"]) for row in rows],
                "mean_losing_share_across_seeds": float(
                    np.mean([row["losing_episode_share"] for row in rows])
                ),
                "cvar5_per_seed": [float(row["cvar5"]) for row in rows],
                "mean_cvar5_across_seeds": float(np.mean([row["cvar5"] for row in rows])),
                "mean_spoiled_per_seed": [float(row["mean_spoiled"]) for row in rows],
                "mean_spoiled_across_seeds": float(np.mean([row["mean_spoiled"] for row in rows])),
            }
        )
    l1_threshold = pd.read_csv(L1_EVAL / "weeks_threshold.csv")
    l1_bayes = pd.read_csv(L1_EVAL / "weeks_bayesian_b1.csv")
    unified = pd.read_csv(UNIFIED)
    l2_threshold = unified.loc[unified["policy"] == "threshold"].copy()
    l2_bayes = unified.loc[unified["policy"] == "bayesian_a"].copy()
    baselines = {
        "L1_threshold_mean_weekly_profit": float(l1_threshold["profit"].mean()),
        "L1_bayesian_b1_mean_weekly_profit": float(l1_bayes["profit"].mean()),
        "L2_threshold_mean_terminal_wealth": float(l2_threshold["terminal_wealth"].mean()),
        "L2_bayesian_a_mean_terminal_wealth": float(l2_bayes["terminal_wealth"].mean()),
        "L2_threshold_mean_trading_profit": float(l2_threshold["trading_profit"].mean()),
        "L2_bayesian_a_mean_trading_profit": float(l2_bayes["trading_profit"].mean()),
    }
    paired = []
    for summary in summaries:
        episodes = pd.read_csv(_slot_dir({"slot": summary["slot"]}) / "episodes.csv")
        if summary["level"] == "L1":
            references = {"threshold": l1_threshold, "bayesian_b1": l1_bayes}
            column = "profit"
            boot_seed = 200001
        else:
            references = {"threshold": l2_threshold, "bayesian_a": l2_bayes}
            column = "terminal_wealth"
            boot_seed = 200004
        for name, reference in references.items():
            result = paired_episode_difference(
                episodes,
                reference,
                column=column,
                n_boot=2000,
                seed=boot_seed,
            )
            result["slot"] = summary["slot"]
            result["reference"] = name
            result["column"] = column
            result["interpretation"] = (
                "scenario-level variation for this fixed trained policy on the validation "
                "slice; not variation across training seeds"
            )
            paired.append(result)
    write_json(ROOT / "per_seed_summaries.json", {"summaries": summaries})
    write_json(
        ROOT / "aggregate_summary.json",
        {
            "training_seed_variability": (
                "Means, sample standard deviations, minima, and maxima are taken across "
                "the three training seeds. They are not confidence intervals from a large "
                "set of independent replications."
            ),
            "groups": aggregate_rows,
            "baselines": baselines,
        },
    )
    write_json(ROOT / "paired_scenario_comparisons.json", {"comparisons": paired, "baselines": baselines})
    print("AGGREGATE written", flush=True)


def _reproduce() -> None:
    text = "\n".join(
        [
            "Run from the repository root with the project virtual environment.",
            "The script reuses valid models, trains only missing slots, and stops on a failure.",
            "",
            ".\\.venv\\Scripts\\python.exe -u results\\eval\\multiseed_confirmation_seeds42_43_44_20261213\\run_confirmation.py --audit-only",
            ".\\.venv\\Scripts\\python.exe -u results\\eval\\multiseed_confirmation_seeds42_43_44_20261213\\run_confirmation.py",
            "",
            "A confirmation_failure.json file blocks another training attempt.",
            "Completed slot directories are left in place.",
            "",
        ]
    )
    (ROOT / "REPRODUCE.txt").write_text(text, encoding="utf-8")


def _stop_if_failed() -> None:
    if FAILURE.exists():
        raise SystemExit(f"confirmation already failed; see {FAILURE}")


def main() -> None:
    audit_only = "--audit-only" in sys.argv
    _stop_if_failed()
    write_json(ROOT / "frozen_configs.json", _frozen())
    _reproduce()
    inventory = _audit()
    if audit_only:
        return
    by_slot = {row["slot"]: row for row in inventory}
    invalid = [row for row in inventory if row["disposition"] == "invalid_not_reused"]
    if invalid:
        write_json(
            FAILURE,
            {"stage": "audit", "invalid": invalid, "traceback": "invalid saved models were not reused"},
        )
        raise SystemExit("invalid saved models were not reused and were not retrained")
    for slot in _slots():
        _materialize(slot, by_slot[slot["slot"]])
    missing = [slot for slot in _slots() if not _done(slot)]
    order = {"dqn": 0, "ppo": 1, "ppo_recurrent": 2}
    missing.sort(key=lambda slot: (order[slot["algorithm"]], slot["level"], slot["seed"]))
    print(f"TRAINING {len(missing)} missing models", flush=True)
    try:
        for slot in missing:
            if by_slot[slot["slot"]]["disposition"] != "missing":
                raise RuntimeError(f"{slot['slot']} was not materialized")
            _train(slot)
        _aggregate()
    except Exception:
        write_json(FAILURE, {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
