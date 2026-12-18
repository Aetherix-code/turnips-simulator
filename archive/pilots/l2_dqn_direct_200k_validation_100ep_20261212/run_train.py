"""Direct L2 DQN for 200,000 steps. One run, seed 42, no L1 weights.

Checkpoint metrics are written as each evaluation finishes. Evaluation uses a
separate environment and deterministic actions. It does not step the training
environment or add to the replay buffer.
"""

from __future__ import annotations

import json
import os
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.dqn import DQNPolicy, build_dqn, make_train_env
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.rollout import RECORD_FIELDS

OUT = Path(__file__).resolve().parent
BASELINE = (
    Path(__file__).resolve().parents[1]
    / "l2_episode_metrics_validation_100ep_20261212"
    / "episodes.csv"
)
BASELINE_META = BASELINE.parent / "metadata.json"
MODEL_PATH = OUT / "dqn_l2_hist_direct_200k_seed42"
TIMESTEPS = 200_000
SEED = 42
MILESTONES = (50_000, 100_000, 150_000)
N_EPISODES = 100
N_WEEKS = 4


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _plain(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _learning_rate(model: DQN) -> float:
    schedule = model.learning_rate
    if callable(schedule):
        return float(schedule(1.0))
    return float(schedule)


def _capture(model: DQN) -> dict:
    buffer = model.replay_buffer
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "exploration_rate": float(model.exploration_rate),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(model._n_updates),
        "replay_size": int(buffer.size()) if buffer is not None else 0,
        "replay_pos": int(buffer.pos) if buffer is not None else 0,
        "training_mode": bool(model.policy.training),
    }


def _restore(model: DQN, snap: dict) -> None:
    random.setstate(snap["random"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch"])
    model.exploration_rate = snap["exploration_rate"]
    model.policy.set_training_mode(snap["training_mode"])


def _evaluate(model: DQN, eval_env, eval_set, steps: int) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    rows: list[dict] = []
    sunday = np.zeros(5, dtype=int)
    sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
    actions: list[int] = []
    for index, weeks in enumerate(eval_set.episodes()):
        obs, info = eval_env.reset(options={"weeks": weeks})
        policy = DQNPolicy(model)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            phase = int(info["state"]["phase"])
            week_index = int(info["state"]["week_index"])
            action = int(policy.act(obs, info))
            actions.append(action)
            if phase == 0:
                sunday[action] += 1
                sunday_by_week[week_index, action] += 1
            obs, _reward, terminated, truncated, info = eval_env.step(action)
        if truncated or not terminated or len(eval_env.week_log) != N_WEEKS:
            raise RuntimeError(f"episode {index} did not finish as four weeks")
        for record in eval_env.week_log:
            row = {"policy": "dqn", "episode": index}
            row.update({field: record[field] for field in RECORD_FIELDS})
            rows.append(row)
    after = _capture(model)
    for key in ("num_timesteps", "n_updates", "replay_size", "replay_pos"):
        if after[key] != snap[key]:
            raise RuntimeError(f"evaluation changed {key}")
    _restore(model, snap)
    episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=N_WEEKS)
    summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    payload = {
        "steps": steps,
        "untrained": steps == 0,
        "eval_seconds": time.perf_counter() - started,
        "metrics": summary,
        "sunday_actions": [int(count) for count in sunday],
        "sunday_actions_by_week": sunday_by_week.astype(int).tolist(),
        "n_validation_episodes": N_EPISODES,
        "note": "Deterministic validation scores. Not a claim about unfinished training.",
    }
    tag = f"{steps:06d}"
    episodes.to_csv(OUT / "checkpoints" / f"episodes_{tag}.csv", index=False)
    _write_json(OUT / "checkpoints" / f"step_{tag}.json", payload)
    print(
        f"CHECKPOINT steps={steps} mean_wealth={summary['mean_terminal_wealth']:.1f} "
        f"median_wealth={summary['median_terminal_wealth']:.1f} "
        f"mean_profit={summary['mean_trading_profit']:.1f} "
        f"losing={summary['losing_episode_share']:.3f} "
        f"cvar_wealth={summary['cvar5_terminal_wealth']:.1f} "
        f"buy_freq={summary['mean_purchase_frequency']:.3f} "
        f"buy_frac={summary['mean_purchase_fraction']:.4f} "
        f"spoiled={summary['mean_spoiled']:.2f} "
        f"sunday={payload['sunday_actions']} seconds={payload['eval_seconds']:.1f}",
        flush=True,
    )
    return {"payload": payload, "actions": actions, "episodes": episodes}


class _Trace(BaseCallback):
    """Record training episodes and Sunday actions. Evaluation is separate."""

    def __init__(self, milestones: tuple[int, ...], evaluate) -> None:
        super().__init__(verbose=0)
        self.milestones = set(milestones)
        self._done: set[int] = set()
        self._evaluate = evaluate
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)
        self.sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
            if int(info.get("phase", -1)) == 1 and info.get("last_action") is not None:
                action = int(info["last_action"])
                week_index = int(info.get("week_index", -1))
                if 0 <= action < 5:
                    self.sunday[action] += 1
                    if 0 <= week_index < N_WEEKS:
                        self.sunday_by_week[week_index, action] += 1
        steps = int(self.num_timesteps)
        if steps % 10_000 == 0:
            print(
                f"PROGRESS steps={steps} episodes={len(self.episode_rewards)} "
                f"exploration_rate={float(self.model.exploration_rate):.4f}",
                flush=True,
            )
        if steps in self.milestones and steps not in self._done:
            self._done.add(steps)
            self._evaluate(self.model, steps)
        return True


def _config_payload(model: DQN, eval_set) -> dict:
    return {
        "algorithm": "standard_dqn",
        "double_dqn": False,
        "level": "L2",
        "n_weeks": N_WEEKS,
        "obs_mode": "hist",
        "observation_dimension": 54,
        "action_space": "Discrete(5)",
        "B0": 100_000,
        "weekly_income": 5_000,
        "risk_mode": "neutral",
        "auto_liquidate_last_slot": False,
        "online_market_generation": True,
        "seed": SEED,
        "device": str(model.device),
        "requested_timesteps": TIMESTEPS,
        "learning_rate": _learning_rate(model),
        "gamma": float(model.gamma),
        "net_arch": list(model.policy.net_arch),
        "buffer_size": int(model.buffer_size),
        "learning_starts": int(model.learning_starts),
        "batch_size": int(model.batch_size),
        "train_freq": int(model.train_freq.frequency),
        "gradient_steps": int(model.gradient_steps),
        "target_update_interval": int(model.target_update_interval),
        "exploration_initial_eps": float(model.exploration_initial_eps),
        "exploration_final_eps": float(model.exploration_final_eps),
        "exploration_fraction": float(model.exploration_fraction),
        "tau": float(model.tau),
        "max_grad_norm": float(model.max_grad_norm),
        "optimize_memory_usage": bool(model.optimize_memory_usage),
        "dataset": eval_set.name,
        "scenario_seed": int(eval_set.seed),
        "n_validation_episodes": N_EPISODES,
        "loaded_l1_weights": False,
        "curriculum": False,
    }


def _compare(final_episodes: pd.DataFrame) -> dict:
    meta = json.loads(BASELINE_META.read_text(encoding="utf-8"))
    if (
        meta.get("dataset") != "validation_L2_4w"
        or int(meta.get("scenario_seed")) != 200_004
        or int(meta.get("n_episodes")) != N_EPISODES
        or int(meta.get("n_weeks")) != N_WEEKS
    ):
        raise RuntimeError("saved baseline is not the same 100 validation episodes")
    saved = pd.read_csv(BASELINE)
    current = final_episodes.sort_values("episode")
    comparison = {
        "scenario_compatible": True,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        "policies": {},
    }
    for name, reference in (
        ("threshold", 398_522.77),
        ("hindsight_full_buy", 1_542_151.18),
    ):
        prior = saved[saved["policy"] == name].sort_values("episode")
        if prior["episode"].tolist() != current["episode"].tolist():
            raise RuntimeError(f"{name} episodes do not align with the DQN validation episodes")
        mean_wealth = float(prior["terminal_wealth"].mean())
        if abs(mean_wealth - reference) > 0.05:
            raise RuntimeError(f"{name} saved mean {mean_wealth} does not match {reference}")
        difference = current["terminal_wealth"].to_numpy(dtype=np.float64) - prior[
            "terminal_wealth"
        ].to_numpy(dtype=np.float64)
        comparison["policies"][name] = {
            "saved_mean_terminal_wealth": mean_wealth,
            "dqn_minus_baseline_mean": float(difference.mean()),
            "role": "privileged reference" if name.startswith("hindsight") else "playable baseline",
        }
    return comparison


def main() -> None:
    if (OUT / "config.json").exists() or MODEL_PATH.with_suffix(".zip").exists():
        raise RuntimeError(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    wall_started = time.perf_counter()
    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != 200_004 or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected validation set {eval_set.name} seed={eval_set.seed}")
    train_env = make_train_env("L2")
    eval_env = make_train_env("L2")
    if (
        train_env.level != "L2"
        or train_env.n_weeks != 4
        or train_env.B0 != 100_000
        or train_env.weekly_income != 5_000
        or train_env.obs_mode != "hist"
        or tuple(train_env.observation_space.shape) != (54,)
        or int(train_env.action_space.n) != 5
        or train_env.risk_mode != "neutral"
        or train_env.auto_liquidate_last_slot
    ):
        raise RuntimeError("L2 training environment does not match the requested configuration")
    model = build_dqn(train_env, seed=SEED)
    if str(model.device) != "cpu" or tuple(model.observation_space.shape) != (54,):
        raise RuntimeError(f"model device/space mismatch: {model.device} {model.observation_space.shape}")
    config = _config_payload(model, eval_set)
    _write_json(OUT / "config.json", config)
    print("CONFIG written", flush=True)

    results: dict[int, dict] = {}

    def evaluate(current: DQN, steps: int) -> None:
        results[steps] = _evaluate(current, eval_env, eval_set, steps)

    evaluate(model, 0)
    trace = _Trace(MILESTONES, evaluate)
    train_started = time.perf_counter()
    model.learn(total_timesteps=TIMESTEPS, callback=trace, progress_bar=False)
    train_elapsed = time.perf_counter() - train_started
    actual = int(model.num_timesteps)
    if actual != TIMESTEPS:
        raise RuntimeError(f"expected {TIMESTEPS} steps, finished at {actual}")
    evaluate(model, actual)
    model.save(MODEL_PATH)
    print(f"MODEL saved {MODEL_PATH}", flush=True)

    loaded = DQN.load(MODEL_PATH, device="cpu")
    final_actions = results[actual]["actions"]
    loaded_actions: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = eval_env.reset(options={"weeks": weeks})
        policy = DQNPolicy(loaded)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            loaded_actions.append(action)
            obs, _reward, terminated, truncated, info = eval_env.step(action)
    save_load_match = loaded_actions == final_actions
    _write_json(
        OUT / "save_load_check.json",
        {"match": save_load_match, "n_actions": len(final_actions), "path": str(MODEL_PATH)},
    )
    if not save_load_match:
        raise RuntimeError("loaded model actions do not match the final in-memory model")

    rewards = trace.episode_rewards
    recent = rewards[-100:]
    buffer = model.replay_buffer
    logger = getattr(model, "_logger", None)
    logged = {}
    if logger is not None:
        logged = {
            key: float(value)
            for key, value in logger.name_to_value.items()
            if key.startswith(("train/", "rollout/"))
        }
    eval_seconds = sum(item["payload"]["eval_seconds"] for item in results.values())
    # The 200k evaluation ran after learn(), so it is not inside train_elapsed.
    # The 50k, 100k, and 150k evaluations ran inside the callback.
    paused = sum(results[step]["payload"]["eval_seconds"] for step in MILESTONES)
    diagnostics = {
        "requested_timesteps": TIMESTEPS,
        "actual_timesteps": actual,
        "completed_training_episodes": len(rewards),
        "mean_training_episode_reward": float(np.mean(rewards)) if rewards else None,
        "mean_last_100_training_episode_reward": float(np.mean(recent)) if recent else None,
        "train_sunday_actions": [int(count) for count in trace.sunday],
        "train_sunday_actions_by_week": trace.sunday_by_week.astype(int).tolist(),
        "exploration_rate": float(model.exploration_rate),
        "n_updates": int(model._n_updates),
        "replay_size": int(buffer.size()) if buffer is not None else 0,
        "replay_capacity": int(model.buffer_size),
        "logged_metrics": logged,
        "learn_wall_seconds_including_mid_checkpoints": train_elapsed,
        "mid_checkpoint_eval_seconds": paused,
        "training_seconds_excluding_mid_checkpoints": train_elapsed - paused,
        "all_validation_eval_seconds": eval_seconds,
        "checkpoint_timing": (
            "Intermediate checkpoints run when the environment step count reaches "
            "the milestone, before that rollout's gradient update. The 200000 "
            "checkpoint runs after learn() returns and matches the saved weights."
        ),
    }
    _write_json(OUT / "training_diagnostics.json", diagnostics)
    results[actual]["episodes"].to_csv(OUT / "episodes_final.csv", index=False)
    comparison = _compare(results[actual]["episodes"])
    _write_json(OUT / "comparison.json", comparison)
    runtime = {
        "wall_seconds": time.perf_counter() - wall_started,
        "training_seconds_excluding_mid_checkpoints": diagnostics[
            "training_seconds_excluding_mid_checkpoints"
        ],
        "validation_eval_seconds": eval_seconds,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "torch": version("torch"),
            "stable_baselines3": version("stable_baselines3"),
        },
        "test_split_accessed": False,
        "rl_models_loaded_before_training": False,
    }
    _write_json(OUT / "runtime.json", runtime)
    print(
        f"TRAIN_DONE steps={actual} episodes={len(rewards)} "
        f"train_seconds={diagnostics['training_seconds_excluding_mid_checkpoints']:.1f} "
        f"eval_seconds={eval_seconds:.1f}",
        flush=True,
    )
    print(f"comparison={json.dumps(comparison)}", flush=True)


if __name__ == "__main__":
    main()
