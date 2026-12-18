"""L2 DQN curriculum. Seed 42. Two stages of exactly 100,000 agent decisions.

Stage 1 trains on SellingOnlyEnv. Stage 2 uses the L1 transfer: online network,
target network, and Adam are kept; the replay buffer, step counter, and epsilon
schedule restart. Fine-tuning collects 1,000 fresh unrestricted transitions
before the first new gradient update.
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
from turnip.agents.dqn_curriculum import (
    finetune_unrestricted,
    load_for_transfer,
    optimizer_signature,
    scheduled_epsilon,
    states_equal,
)
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.rollout import RECORD_FIELDS
from turnip.selling_only import SellingOnlyEnv

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "l2_episode_metrics_validation_100ep_20261212"
DQN_DIR = ROOT / "l2_dqn_direct_200k_validation_100ep_20261212"
PPO_DIR = ROOT / "l2_ppo_direct_200k_validation_100ep_20261212"
CURRICULUM_PPO_DIR = ROOT / "l2_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
RECURRENT_DIR = ROOT / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
SELLER_PATH = OUT / "dqn_l2_curriculum_seller_100k_seed42"
FINAL_PATH = OUT / "dqn_l2_curriculum_full_100k_seed42"
STAGE_STEPS = 100_000
SEED = 42
N_EPISODES = 100
N_WEEKS = 4
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "ppo": 115_000.0,
    "ppo_curriculum": 115_000.0,
    "ppo_recurrent": 461_622.41,
    "hindsight_full_buy": 1_542_151.18,
}
OUTPUTS = (
    "config.json",
    "stage1_diagnostics.json",
    "transfer.json",
    "warmup_seller.json",
    "warmup_full.json",
    "training_diagnostics.json",
    "episodes_final.csv",
    "comparison.json",
    "runtime.json",
    "save_load_check.json",
    "dqn_l2_curriculum_seller_100k_seed42.zip",
    "dqn_l2_curriculum_full_100k_seed42.zip",
)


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


class _StepCounter:
    """Count TurnipEnv.step calls, including purchases the wrapper adds."""

    def __init__(self, env: TurnipEnv) -> None:
        self.n = 0
        self._env = env
        self._step = env.step
        env.step = self._call  # type: ignore[method-assign]

    def _call(self, action: int):
        self.n += 1
        return self._step(action)

    def restore(self) -> None:
        self._env.step = self._step  # type: ignore[method-assign]


def _capture(model: DQN) -> dict:
    buffer = model.replay_buffer
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "exploration_rate": float(model.exploration_rate),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(model._n_updates),
        "n_calls": int(model._n_calls),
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


def _unchanged(model: DQN, snap: dict) -> bool:
    buffer = model.replay_buffer
    size = int(buffer.size()) if buffer is not None else 0
    pos = int(buffer.pos) if buffer is not None else 0
    return (
        int(model.num_timesteps) == snap["num_timesteps"]
        and int(model._n_updates) == snap["n_updates"]
        and int(model._n_calls) == snap["n_calls"]
        and size == snap["replay_size"]
        and pos == snap["replay_pos"]
        and float(model.exploration_rate) == snap["exploration_rate"]
    )


def _rows_from_log(env: TurnipEnv, episode: int, policy: str) -> list[dict]:
    rows = []
    for record in env.week_log:
        row = {"policy": policy, "episode": episode}
        row.update({field: record[field] for field in RECORD_FIELDS})
        rows.append(row)
    return rows


def _mean_q(model: DQN, observations: np.ndarray) -> list[float]:
    tensor, _vectorized = model.policy.obs_to_tensor(observations)
    with torch.no_grad():
        values = model.q_net(tensor)
    return [float(value) for value in values.mean(dim=0).detach().cpu().tolist()]


def _finish_payload(
    steps: int,
    *,
    stage: str,
    summary: dict,
    sunday: list[int],
    sunday_by_week: list[list[int]],
    q_values: list[list[float]] | None,
    automatic: bool,
    seconds: float,
    episodes: pd.DataFrame,
    extra: dict | None = None,
) -> dict:
    payload = {
        "steps": steps,
        "stage": stage,
        "eval_seconds": seconds,
        "metrics": summary,
        "sunday_actions": sunday,
        "sunday_actions_by_week": sunday_by_week,
        "sunday_purchases_are_automatic": automatic,
        "mean_sunday_q_values_by_week": q_values,
        "n_validation_episodes": N_EPISODES,
    }
    if extra:
        payload.update(extra)
    tag = f"{stage}_{steps:06d}"
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    episodes.to_csv(OUT / "checkpoints" / f"episodes_{tag}.csv", index=False)
    _write_json(OUT / "checkpoints" / f"step_{tag}.json", payload)
    print(
        f"CHECKPOINT stage={stage} steps={steps} automatic_sunday={automatic} "
        f"mean_wealth={summary['mean_terminal_wealth']:.1f} "
        f"median_wealth={summary['median_terminal_wealth']:.1f} "
        f"sd_wealth={summary['sd_terminal_wealth']:.1f} "
        f"mean_profit={summary['mean_trading_profit']:.1f} "
        f"losing={summary['losing_episode_share']:.3f} "
        f"cvar_wealth={summary['cvar5_terminal_wealth']:.1f} "
        f"buy_freq={summary['mean_purchase_frequency']:.3f} "
        f"buy_frac={summary['mean_purchase_fraction']:.4f} "
        f"spoiled={summary['mean_spoiled']:.2f} "
        f"sunday={sunday} seconds={seconds:.1f}",
        flush=True,
    )
    return payload


def _evaluate_selling(model: DQN, env: SellingOnlyEnv, eval_set, steps: int) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = env.reset(options={"weeks": weeks})
            policy = DQNPolicy(model)
            policy.reset(info)
            terminated = truncated = False
            while not (terminated or truncated):
                if "privileged" in info:
                    raise RuntimeError("selling evaluation exposed privileged info")
                action = int(policy.act(obs, info))
                obs, _reward, terminated, truncated, info = env.step(action)
            if truncated or not terminated or len(env.week_log) != N_WEEKS:
                raise RuntimeError(f"selling episode {index} did not finish as four weeks")
            rows.extend(_rows_from_log(env.unwrapped, index, "dqn_curriculum_seller"))
        frame = pd.DataFrame(rows)
        for record in frame.itertuples(index=False):
            if int(record.bought) != int(record.wealth_start) // int(record.base):
                raise RuntimeError("a selling-only week did not buy the action-4 quantity")
        episodes = aggregate_episodes(frame, n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("selling evaluation changed training state")
    sunday = [0, 0, 0, 0, N_EPISODES * N_WEEKS]
    by_week = [[0, 0, 0, 0, N_EPISODES] for _ in range(N_WEEKS)]
    return {
        "payload": _finish_payload(
            steps,
            stage="seller",
            summary=summary,
            sunday=sunday,
            sunday_by_week=by_week,
            q_values=None,
            automatic=True,
            seconds=time.perf_counter() - started,
            episodes=episodes,
            extra={
                "note": (
                    "Sunday action 4 is executed by SellingOnlyEnv on every week. "
                    "The counts are those automatic purchases, not actions chosen by the network."
                )
            },
        ),
        "episodes": episodes,
    }


def _evaluate_full(model: DQN, env: TurnipEnv, eval_set, steps: int, *, stage: str) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        actions: list[int] = []
        sunday = np.zeros(5, dtype=int)
        sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
        sunday_obs: list[np.ndarray] = []
        sunday_weeks: list[int] = []
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = env.reset(options={"weeks": weeks})
            policy = DQNPolicy(model)
            policy.reset(info)
            terminated = truncated = False
            while not (terminated or truncated):
                phase = int(info["state"]["phase"])
                week_index = int(info["state"]["week_index"])
                action = int(policy.act(obs, info))
                actions.append(action)
                if phase == 0:
                    sunday_obs.append(np.array(obs, copy=True))
                    sunday_weeks.append(week_index)
                    sunday[action] += 1
                    sunday_by_week[week_index, action] += 1
                obs, _reward, terminated, truncated, info = env.step(action)
            if truncated or not terminated or len(env.week_log) != N_WEEKS:
                raise RuntimeError(f"unrestricted episode {index} did not finish as four weeks")
            rows.extend(_rows_from_log(env, index, "dqn_curriculum"))
        week_ids = np.asarray(sunday_weeks)
        stacked = np.stack(sunday_obs)
        q_by_week = []
        for week_index in range(N_WEEKS):
            chosen = stacked[week_ids == week_index]
            if len(chosen) != N_EPISODES:
                raise RuntimeError(f"week {week_index} has {len(chosen)} Sundays")
            q_by_week.append(_mean_q(model, chosen))
        episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("unrestricted evaluation changed training state")
    return {
        "payload": _finish_payload(
            steps,
            stage=stage,
            summary=summary,
            sunday=[int(count) for count in sunday],
            sunday_by_week=sunday_by_week.astype(int).tolist(),
            q_values=q_by_week,
            automatic=False,
            seconds=time.perf_counter() - started,
            episodes=episodes,
        ),
        "actions": actions,
        "episodes": episodes,
    }


class _Trace(BaseCallback):
    def __init__(self, milestones: tuple[int, ...], evaluate, *, updates_at_start: int, stage_name: str) -> None:
        super().__init__(verbose=0)
        self._milestones = milestones
        self._evaluate = evaluate
        self.updates_at_start = updates_at_start
        self.stage_name = stage_name
        self.done: set[int] = set()
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)
        self.sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
        self.sunday_warmup = np.zeros(5, dtype=int)
        self.warmup: dict = {"updates_at_start": updates_at_start}
        self._warmup_checked = False

    def _on_step(self) -> bool:
        steps = int(self.num_timesteps)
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
                    if steps <= int(self.model.learning_starts):
                        self.sunday_warmup[action] += 1
        buffer = self.model.replay_buffer
        if steps in (1_000, 1_004):
            self.warmup[f"updates_at_{steps}_before_store_and_train"] = int(self.model._n_updates)
            self.warmup[f"replay_size_at_{steps}_before_store"] = int(buffer.size())
        if steps % 10_000 == 0:
            print(
                f"PROGRESS stage={self.stage_name} steps={steps} "
                f"episodes={len(self.episode_rewards)} "
                f"updates={int(self.model._n_updates)} "
                f"exploration={float(self.model.exploration_rate):.4f} "
                f"replay={int(buffer.size())}",
                flush=True,
            )
        return True

    def _on_rollout_start(self) -> None:
        steps = int(self.model.num_timesteps)
        if steps == 1_004 and not self._warmup_checked:
            self._warmup_checked = True
            buffer = self.model.replay_buffer
            updates = int(self.model._n_updates)
            replay = int(buffer.size())
            self.warmup["updates_after_first_train"] = updates
            self.warmup["replay_size_after_first_train"] = replay
            self.warmup["first_update_follows_1004_stored_transitions"] = (
                self.warmup.get("updates_at_1000_before_store_and_train") == self.updates_at_start
                and self.warmup.get("updates_at_1004_before_store_and_train") == self.updates_at_start
                and updates == self.updates_at_start + 1
                and replay == 1_004
            )
            _write_json(OUT / f"warmup_{self.stage_name}.json", self.warmup)
            print(f"WARMUP stage={self.stage_name} {json.dumps(self.warmup)}", flush=True)
            if not self.warmup["first_update_follows_1004_stored_transitions"]:
                raise RuntimeError("gradient updates began before 1004 fresh transitions were stored")
        if steps in self._milestones and steps not in self.done:
            self.done.add(steps)
            self._evaluate(self.model, steps)

    def _on_training_end(self) -> None:
        return None


def _saved_summary(frame: pd.DataFrame, name: str, reference: float) -> dict:
    chosen = frame[frame["policy"] == name].sort_values("episode")
    if chosen["episode"].tolist() != list(range(N_EPISODES)):
        raise RuntimeError(f"{name} episodes are not 0..{N_EPISODES - 1}")
    summary = summarize_episodes(chosen)
    mean_wealth = float(summary["mean_terminal_wealth"])
    if abs(mean_wealth - reference) > 0.05:
        raise RuntimeError(f"{name} saved mean {mean_wealth} does not match {reference}")
    return {key: _plain(value) for key, value in summary.items()}


def _compare(final_episodes: pd.DataFrame, budgets: dict) -> dict:
    meta = json.loads((BASELINE_DIR / "metadata.json").read_text(encoding="utf-8"))
    configs = {
        "dqn": json.loads((DQN_DIR / "config.json").read_text(encoding="utf-8")),
        "ppo": json.loads((PPO_DIR / "config.json").read_text(encoding="utf-8")),
        "ppo_curriculum": json.loads((CURRICULUM_PPO_DIR / "config.json").read_text(encoding="utf-8")),
        "ppo_recurrent": json.loads((RECURRENT_DIR / "config.json").read_text(encoding="utf-8")),
    }
    if meta.get("dataset") != "validation_L2_4w" or int(meta.get("scenario_seed")) != 200_004:
        raise RuntimeError("threshold baseline is not validation_L2_4w seed 200004")
    for name, config in configs.items():
        if config.get("dataset") != "validation_L2_4w" or int(config.get("scenario_seed")) != 200_004:
            raise RuntimeError(f"{name} baseline is not the same validation set")
    frames = {
        "threshold": pd.read_csv(BASELINE_DIR / "episodes.csv"),
        "hindsight_full_buy": pd.read_csv(BASELINE_DIR / "episodes.csv"),
        "dqn": pd.read_csv(DQN_DIR / "episodes_final.csv"),
        "ppo": pd.read_csv(PPO_DIR / "episodes_final.csv"),
        "ppo_curriculum": pd.read_csv(CURRICULUM_PPO_DIR / "episodes_final.csv"),
        "ppo_recurrent": pd.read_csv(RECURRENT_DIR / "episodes_final.csv"),
    }
    direct = json.loads((DQN_DIR / "training_diagnostics.json").read_text(encoding="utf-8"))
    current = final_episodes.sort_values("episode")
    comparison = {
        "scenario_compatible": True,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        "attribution_note": (
            "A difference between direct DQN and curriculum DQN cannot be attributed "
            "only to selling-only pretraining. Fine-tuning also discards the replay "
            "buffer and restarts the epsilon schedule, including a new 1,000-step warmup."
        ),
        "direct_dqn_saved_budget": {
            "actual_timesteps": int(direct["actual_timesteps"]),
            "n_updates": int(direct["n_updates"]),
        },
        "curriculum_budget": budgets,
        "policies": {},
    }
    roles = {
        "threshold": "playable baseline",
        "dqn": "previously trained direct DQN",
        "ppo": "previously trained direct memoryless PPO",
        "ppo_curriculum": "previously trained curriculum memoryless PPO",
        "ppo_recurrent": "previously trained direct Recurrent PPO",
        "hindsight_full_buy": "privileged reference",
    }
    for name, reference in REFERENCES.items():
        prior = frames[name][frames[name]["policy"] == name].sort_values("episode")
        if prior["episode"].tolist() != current["episode"].tolist():
            raise RuntimeError(f"{name} episodes do not align")
        summary = _saved_summary(frames[name], name, reference)
        difference = current["terminal_wealth"].to_numpy(dtype=np.float64) - prior[
            "terminal_wealth"
        ].to_numpy(dtype=np.float64)
        comparison["policies"][name] = {
            "saved_metrics": summary,
            "curriculum_minus_baseline_mean_terminal_wealth": float(difference.mean()),
            "role": roles[name],
        }
    return comparison


def _assert_l2(env: TurnipEnv) -> None:
    if (
        env.level != "L2"
        or env.n_weeks != 4
        or env.B0 != 100_000
        or env.weekly_income != 5_000
        or env.obs_mode != "hist"
        or tuple(env.observation_space.shape) != (54,)
        or int(env.action_space.n) != 5
        or env.risk_mode != "neutral"
        or env.auto_liquidate_last_slot
        or env._fixed_weeks is not None
    ):
        raise RuntimeError("L2 environment does not match the requested configuration")


def _assert_dqn(model: DQN) -> None:
    if (
        str(model.device) != "cpu"
        or int(model.n_envs) != 1
        or tuple(model.observation_space.shape) != (54,)
        or list(model.policy.net_arch) != [128, 128]
        or abs(_learning_rate(model) - 1e-4) > 1e-12
        or float(model.gamma) != 1.0
        or int(model.buffer_size) != 50_000
        or int(model.learning_starts) != 1_000
        or int(model.batch_size) != 64
        or int(model.train_freq.frequency) != 4
        or int(model.gradient_steps) != 1
        or int(model.target_update_interval) != 1_000
        or float(model.exploration_initial_eps) != 1.0
        or float(model.exploration_final_eps) != 0.05
        or float(model.exploration_fraction) != 0.3
    ):
        raise RuntimeError("DQN hyperparameters do not match the direct L2 run")


def _logged(model: DQN) -> dict[str, float]:
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    values = logger.name_to_value
    keys = ("train/loss", "train/n_updates", "train/learning_rate", "rollout/exploration_rate")
    return {key: float(values[key]) for key in keys if key in values}


def _stage_diagnostics(
    name: str,
    model: DQN,
    trace: _Trace,
    *,
    started_updates: int,
    inner_steps: int,
    train_seconds: float,
    eval_seconds: float,
    phase1_note: str,
) -> dict:
    rewards = trace.episode_rewards
    recent = rewards[-100:]
    return {
        "stage": name,
        "requested_agent_decisions": STAGE_STEPS,
        "actual_agent_decisions": STAGE_STEPS,
        "underlying_environment_steps": inner_steps,
        "gradient_updates": int(model._n_updates) - started_updates,
        "n_updates_end": int(model._n_updates),
        "n_calls_end": int(model._n_calls),
        "num_timesteps_end": int(model.num_timesteps),
        "exploration_rate": float(model.exploration_rate),
        "scheduled_epsilon_at_0": scheduled_epsilon(model, 0.0),
        "scheduled_epsilon_at_50000": scheduled_epsilon(model, 0.5),
        "scheduled_epsilon_at_100000": scheduled_epsilon(model, 1.0),
        "replay_size": int(model.replay_buffer.size()),
        "completed_training_episodes": len(rewards),
        "mean_training_episode_reward": float(np.mean(rewards)) if rewards else None,
        "mean_last_100_training_episode_reward": float(np.mean(recent)) if recent else None,
        "sampled_phase1_actions": [int(count) for count in trace.sunday],
        "sampled_phase1_actions_by_week": trace.sunday_by_week.astype(int).tolist(),
        "sampled_phase1_warmup_actions": [int(count) for count in trace.sunday_warmup],
        "sampled_phase1_note": phase1_note,
        "warmup": trace.warmup,
        "logged_metrics": _logged(model),
        "training_seconds_excluding_checkpoints": train_seconds,
        "validation_eval_seconds": eval_seconds,
    }


def main() -> None:
    existing = [name for name in OUTPUTS if (OUT / name).exists()]
    if existing or (OUT / "checkpoints").exists():
        raise RuntimeError(f"refusing to overwrite existing outputs: {existing}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir()
    wall_started = time.perf_counter()
    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != 200_004 or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected validation set {eval_set.name} seed={eval_set.seed}")
    raw = make_train_env("L2")
    _assert_l2(raw)
    seller_counter = _StepCounter(raw)
    seller_train = SellingOnlyEnv(raw)
    seller_eval = SellingOnlyEnv(make_train_env("L2"))
    full_eval = make_train_env("L2")
    _assert_l2(seller_eval.unwrapped)
    _assert_l2(full_eval)
    model = build_dqn(seller_train, seed=SEED)
    _assert_dqn(model)
    _write_json(
        OUT / "config.json",
        {
            "algorithm": "standard_dqn_curriculum",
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
            "device": "cpu",
            "n_envs": 1,
            "stage1_requested_agent_decisions": STAGE_STEPS,
            "stage2_requested_agent_decisions": STAGE_STEPS,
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
            "loaded_l1_weights": False,
            "loaded_previous_dqn": False,
            "dataset": eval_set.name,
            "scenario_seed": int(eval_set.seed),
            "n_validation_episodes": N_EPISODES,
            "stage2_transfer": (
                "load restores q_net, q_net_target, and Adam; "
                "finetune_unrestricted clears the replay buffer and calls "
                "learn(reset_num_timesteps=True)"
            ),
        },
    )
    print("CONFIG written", flush=True)
    results: dict[tuple[str, int], dict] = {}

    def evaluate_seller(current: DQN, steps: int) -> None:
        results[("seller", steps)] = _evaluate_selling(current, seller_eval, eval_set, steps)

    seller_trace = _Trace((0, 50_000), evaluate_seller, updates_at_start=0, stage_name="seller")
    seller_started = time.perf_counter()
    model.learn(total_timesteps=STAGE_STEPS, callback=seller_trace, progress_bar=False)
    seller_elapsed = time.perf_counter() - seller_started
    seller_counter.restore()
    if int(model.num_timesteps) != STAGE_STEPS:
        raise RuntimeError(f"unexpected seller steps {int(model.num_timesteps)}")
    model.save(SELLER_PATH)
    print(f"SELLER saved {SELLER_PATH}", flush=True)
    seller_eval_during = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "seller"
    )
    evaluate_seller(model, STAGE_STEPS)
    seller_eval_seconds = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "seller"
    )
    stage1 = _stage_diagnostics(
        "selling_only",
        model,
        seller_trace,
        started_updates=0,
        inner_steps=seller_counter.n,
        train_seconds=seller_elapsed - seller_eval_during,
        eval_seconds=seller_eval_seconds,
        phase1_note=(
            "These phase-1 counts are automatic wrapper purchases seen when a "
            "Saturday step returns the next Monday. They are not agent Sunday choices. "
            "The reset purchase is not included, because reset is not an agent step."
        ),
    )
    _write_json(OUT / "stage1_diagnostics.json", stage1)

    full_raw = make_train_env("L2")
    _assert_l2(full_raw)
    full_counter = _StepCounter(full_raw)
    transferred = load_for_transfer(SELLER_PATH, full_raw)
    _assert_dqn(transferred)
    online_match = states_equal(transferred.q_net, model.q_net)
    target_match = states_equal(transferred.q_net_target, model.q_net_target)
    optim_match = optimizer_signature(transferred) == optimizer_signature(model)
    replay_size = int(transferred.replay_buffer.size()) if transferred.replay_buffer else -1
    transfer = {
        "online_match": online_match,
        "target_match": target_match,
        "optimizer_match": optim_match,
        "optimizer_signature": list(optimizer_signature(transferred)),
        "replay_size": replay_size,
        "replay_pos": int(transferred.replay_buffer.pos),
        "loaded_num_timesteps": int(transferred.num_timesteps),
        "loaded_n_updates": int(transferred._n_updates),
        "loaded_n_calls": int(transferred._n_calls),
        "learning_starts": int(transferred.learning_starts),
        "last_obs_is_none": transferred._last_obs is None,
        "scheduled_epsilon_at_stage_fraction_0": scheduled_epsilon(transferred, 0.0),
        "scheduled_epsilon_at_stage_fraction_0_5": scheduled_epsilon(transferred, 0.5),
        "rng_note": "DQN.load calls set_random_seed with the saved seed.",
        "counter_note": (
            "finetune_unrestricted calls learn(reset_num_timesteps=True), so the "
            "saved stage-2 counter restarts at zero. _n_updates is not cleared."
        ),
    }
    _write_json(OUT / "transfer.json", transfer)
    print(
        "TRANSFER "
        f"online={online_match} target={target_match} optim={optim_match} "
        f"replay={replay_size} steps={transfer['loaded_num_timesteps']} "
        f"updates={transfer['loaded_n_updates']} calls={transfer['loaded_n_calls']}",
        flush=True,
    )
    if not (
        online_match
        and target_match
        and optim_match
        and replay_size == 0
        and transfer["replay_pos"] == 0
        and transfer["last_obs_is_none"]
        and transfer["loaded_num_timesteps"] == STAGE_STEPS
        and transfer["loaded_n_updates"] == stage1["gradient_updates"]
    ):
        raise RuntimeError("transfer did not restore the networks onto an empty buffer")

    updates_before = int(transferred._n_updates)
    results[("full", 0)] = _evaluate_full(
        transferred, full_eval, eval_set, 0, stage="full_before_finetune"
    )

    def evaluate_full(current: DQN, steps: int) -> None:
        results[("full", steps)] = _evaluate_full(current, full_eval, eval_set, steps, stage="full")

    finetune_trace = _Trace(
        (50_000,),
        evaluate_full,
        updates_at_start=updates_before,
        stage_name="full",
    )
    finetune_started = time.perf_counter()
    returned_updates = finetune_unrestricted(transferred, STAGE_STEPS, finetune_trace)
    finetune_elapsed = time.perf_counter() - finetune_started
    full_counter.restore()
    if returned_updates != updates_before or int(transferred.num_timesteps) != STAGE_STEPS:
        raise RuntimeError("fine-tuning did not restart the step counter for exactly 100000 steps")
    transferred.save(FINAL_PATH)
    print(f"FINAL saved {FINAL_PATH}", flush=True)
    full_eval_during = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full"
    )
    evaluate_full(transferred, STAGE_STEPS)
    final = results[("full", STAGE_STEPS)]

    loaded = DQN.load(FINAL_PATH, device="cpu")
    loaded_actions: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = full_eval.reset(options={"weeks": weeks})
        policy = DQNPolicy(loaded)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            loaded_actions.append(action)
            obs, _reward, terminated, truncated, info = full_eval.step(action)
    match = loaded_actions == final["actions"]
    _write_json(
        OUT / "save_load_check.json",
        {
            "match": match,
            "n_actions": len(final["actions"]),
            "path": str(FINAL_PATH),
            "saved_num_timesteps": int(loaded.num_timesteps),
            "saved_num_timesteps_note": (
                "The zip stores the restarted stage-2 counter, 100000, "
                "not the 200000 agent decisions across both stages."
            ),
        },
    )
    if not match:
        raise RuntimeError("loaded final model actions do not match the in-memory model")

    full_eval_seconds = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full"
    )
    pre_finetune_eval = results[("full", 0)]["payload"]["eval_seconds"]
    in_loop_finetune_eval = full_eval_during - pre_finetune_eval
    stage2 = _stage_diagnostics(
        "unrestricted_finetune",
        transferred,
        finetune_trace,
        started_updates=updates_before,
        inner_steps=full_counter.n,
        train_seconds=finetune_elapsed - in_loop_finetune_eval,
        eval_seconds=full_eval_seconds - pre_finetune_eval,
        phase1_note=(
            "These are Sunday actions sampled by the unrestricted policy during "
            "fine-tuning. The observation returned with phase 1 is the Monday "
            "after that purchase. Warmup counts are the first learning_starts steps."
        ),
    )
    budgets = {
        "stage1_agent_decisions": STAGE_STEPS,
        "stage1_underlying_environment_steps": stage1["underlying_environment_steps"],
        "stage1_gradient_updates": stage1["gradient_updates"],
        "stage2_agent_decisions": STAGE_STEPS,
        "stage2_underlying_environment_steps": stage2["underlying_environment_steps"],
        "stage2_gradient_updates": stage2["gradient_updates"],
        "total_agent_decisions": STAGE_STEPS * 2,
        "total_underlying_environment_steps": stage1["underlying_environment_steps"]
        + stage2["underlying_environment_steps"],
        "total_gradient_updates": stage1["gradient_updates"] + stage2["gradient_updates"],
        "stage2_saved_num_timesteps": int(transferred.num_timesteps),
        "exploration": {
            "each_stage_resets_the_schedule": True,
            "initial_epsilon": 1.0,
            "final_epsilon": 0.05,
            "exploration_fraction": 0.3,
            "decay_agent_decisions": 30_000,
            "random_warmup_agent_decisions": 1_000,
            "stage1_end_exploration_rate": stage1["exploration_rate"],
            "stage2_end_exploration_rate": stage2["exploration_rate"],
        },
    }
    _write_json(
        OUT / "training_diagnostics.json",
        {"stage1": stage1, "stage2": stage2, "budgets": budgets},
    )
    final["episodes"].to_csv(OUT / "episodes_final.csv", index=False)
    comparison = _compare(final["episodes"], budgets)
    _write_json(OUT / "comparison.json", comparison)
    runtime = {
        "wall_seconds": time.perf_counter() - wall_started,
        "stage1_training_seconds": stage1["training_seconds_excluding_checkpoints"],
        "stage1_eval_seconds": stage1["validation_eval_seconds"],
        "pre_finetune_unrestricted_eval_seconds": pre_finetune_eval,
        "stage2_training_seconds": stage2["training_seconds_excluding_checkpoints"],
        "stage2_eval_seconds": stage2["validation_eval_seconds"],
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
        f"TRAIN_DONE seller_steps={STAGE_STEPS} seller_env_steps={seller_counter.n} "
        f"full_steps={STAGE_STEPS} full_env_steps={full_counter.n} "
        f"updates={budgets['total_gradient_updates']} "
        f"buy_freq={final['payload']['metrics']['mean_purchase_frequency']}",
        flush=True,
    )
    for name, item in comparison["policies"].items():
        print(
            f"COMPARE {name} gap={item['curriculum_minus_baseline_mean_terminal_wealth']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
