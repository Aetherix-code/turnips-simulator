"""L2 memoryless PPO curriculum. Seed 42. Two stages, no L1 weights.

Stage 1 trains on SellingOnlyEnv for 100,000 agent decisions. The wrapper buys
each Sunday, so those purchases are not agent decisions. Stage 2 loads that
model onto the unrestricted L2 environment and trains for 100,000 more agent
decisions. SB3 finishes each stage on a 128-step rollout boundary.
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.curriculum import optimizer_signature, policy_signature
from turnip.agents.ppo import (
    PPOPolicy,
    TRAIN_METRIC_KEYS,
    action_probabilities,
    build_ppo,
    due_milestones,
    make_train_env,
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
RECURRENT_DIR = ROOT / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
SELLER_PATH = OUT / "ppo_l2_curriculum_seller_100k_seed42"
FINAL_PATH = OUT / "ppo_l2_curriculum_full_100k_seed42"
STAGE_STEPS = 100_000
SEED = 42
N_EPISODES = 100
N_WEEKS = 4
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "ppo": 115_000.0,
    "ppo_recurrent": 461_622.41,
    "hindsight_full_buy": 1_542_151.18,
}
OUTPUTS = (
    "config.json",
    "stage1_diagnostics.json",
    "transfer.json",
    "training_diagnostics.json",
    "episodes_final.csv",
    "comparison.json",
    "runtime.json",
    "save_load_check.json",
    "ppo_l2_curriculum_seller_100k_seed42.zip",
    "ppo_l2_curriculum_full_100k_seed42.zip",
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


def _schedule_value(value: object) -> float:
    if callable(value):
        return float(value(1.0))
    return float(value)


def _logged(model: PPO) -> dict[str, float]:
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    values = logger.name_to_value
    return {key: float(values[key]) for key in TRAIN_METRIC_KEYS if key in values}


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


def _capture(model: PPO) -> dict:
    buffer = model.rollout_buffer
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(model._n_updates),
        "buffer_pos": int(buffer.pos),
        "buffer_full": bool(buffer.full),
        "training": bool(model.policy.training),
    }


def _restore(model: PPO, snap: dict) -> None:
    random.setstate(snap["random"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch"])
    model.policy.set_training_mode(snap["training"])


def _unchanged(model: PPO, snap: dict) -> bool:
    buffer = model.rollout_buffer
    return (
        int(model.num_timesteps) == snap["num_timesteps"]
        and int(model._n_updates) == snap["n_updates"]
        and int(buffer.pos) == snap["buffer_pos"]
        and bool(buffer.full) == snap["buffer_full"]
    )


def _rows_from_log(env: TurnipEnv, episode: int, policy: str) -> list[dict]:
    rows = []
    for record in env.week_log:
        row = {"policy": policy, "episode": episode}
        row.update({field: record[field] for field in RECORD_FIELDS})
        rows.append(row)
    return rows


def _finish_payload(
    steps: int,
    *,
    stage: str,
    after_update: bool,
    milestones: list[int],
    summary: dict,
    sunday: list[int],
    sunday_by_week: list[list[int]],
    probabilities: list[list[float]] | None,
    automatic: bool,
    seconds: float,
    episodes: pd.DataFrame,
) -> dict:
    payload = {
        "steps": steps,
        "stage": stage,
        "requested_milestone": milestones,
        "after_gradient_update": after_update,
        "eval_seconds": seconds,
        "metrics": summary,
        "sunday_actions": sunday,
        "sunday_actions_by_week": sunday_by_week,
        "sunday_purchases_are_automatic": automatic,
        "mean_sunday_action_probabilities_by_week": probabilities,
        "n_validation_episodes": N_EPISODES,
    }
    tag = f"{stage}_{steps:06d}"
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    episodes.to_csv(OUT / "checkpoints" / f"episodes_{tag}.csv", index=False)
    _write_json(OUT / "checkpoints" / f"step_{tag}.json", payload)
    print(
        f"CHECKPOINT stage={stage} steps={steps} after_update={after_update} "
        f"automatic_sunday={automatic} "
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


def _evaluate_selling(model: PPO, env: SellingOnlyEnv, eval_set, steps: int, *, after_update: bool, milestones: list[int]) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        actions: list[int] = []
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = env.reset(options={"weeks": weeks})
            policy = PPOPolicy(model)
            policy.reset(info)
            terminated = truncated = False
            while not (terminated or truncated):
                if "privileged" in info:
                    raise RuntimeError("selling evaluation exposed privileged info")
                action = int(policy.act(obs, info))
                actions.append(action)
                obs, _reward, terminated, truncated, info = env.step(action)
            if truncated or not terminated or len(env.week_log) != N_WEEKS:
                raise RuntimeError(f"selling episode {index} did not finish as four weeks")
            rows.extend(_rows_from_log(env.unwrapped, index, "ppo_curriculum_seller"))
        frame = pd.DataFrame(rows)
        episodes = aggregate_episodes(frame, n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
        sunday = [0, 0, 0, 0, N_EPISODES * N_WEEKS]
        by_week = [[0, 0, 0, 0, N_EPISODES] for _ in range(N_WEEKS)]
        for record in frame.itertuples(index=False):
            quantity = int(record.wealth_start) // int(record.base)
            if int(record.bought) != quantity:
                raise RuntimeError("a selling-only week did not buy the action-4 quantity")
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("selling evaluation changed training state")
    payload = _finish_payload(
        steps,
        stage="seller",
        after_update=after_update,
        milestones=milestones,
        summary=summary,
        sunday=sunday,
        sunday_by_week=by_week,
        probabilities=None,
        automatic=True,
        seconds=time.perf_counter() - started,
        episodes=episodes,
    )
    payload["note"] = (
        "Sunday action 4 is executed by SellingOnlyEnv on every week. "
        "The counts are those automatic purchases, not actions chosen by the policy."
    )
    _write_json(OUT / "checkpoints" / f"step_seller_{steps:06d}.json", payload)
    return {"payload": payload, "episodes": episodes}


def _evaluate_full(model: PPO, env: TurnipEnv, eval_set, steps: int, *, after_update: bool, milestones: list[int], stage: str) -> dict:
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
            policy = PPOPolicy(model)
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
            rows.extend(_rows_from_log(env, index, "ppo_curriculum"))
        probabilities = action_probabilities(model, np.stack(sunday_obs))
        week_ids = np.asarray(sunday_weeks)
        mean_probabilities = []
        for week_index in range(N_WEEKS):
            chosen = probabilities[week_ids == week_index]
            if len(chosen) != N_EPISODES:
                raise RuntimeError(f"week {week_index} has {len(chosen)} Sundays")
            mean_probabilities.append([float(value) for value in chosen.mean(axis=0)])
        episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("unrestricted evaluation changed training state")
    payload = _finish_payload(
        steps,
        stage=stage,
        after_update=after_update,
        milestones=milestones,
        summary=summary,
        sunday=[int(count) for count in sunday],
        sunday_by_week=sunday_by_week.astype(int).tolist(),
        probabilities=mean_probabilities,
        automatic=False,
        seconds=time.perf_counter() - started,
        episodes=episodes,
    )
    return {"payload": payload, "actions": actions, "episodes": episodes}


class _Trace(BaseCallback):
    def __init__(self, milestones: tuple[int, ...], evaluate) -> None:
        super().__init__(verbose=0)
        self._milestones = milestones
        self._evaluate = evaluate
        self.done: set[int] = set()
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
        if steps % 10_000 < 128 and steps % 128 == 0:
            print(
                f"PROGRESS steps={steps} episodes={len(self.episode_rewards)} "
                f"updates={int(self.model._n_updates)}",
                flush=True,
            )
        return True

    def _on_rollout_start(self) -> None:
        self._eval_due(after_update=int(self.model.num_timesteps) > 0 and int(self.model._n_updates) > 0)

    def _on_training_end(self) -> None:
        self._eval_due(after_update=True)

    def _eval_due(self, *, after_update: bool) -> None:
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, self._milestones, self.done)
        if not due:
            return
        self.done.update(due)
        self._evaluate(self.model, steps, after_update=after_update, milestones=[int(item) for item in due])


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
        "ppo_recurrent": pd.read_csv(RECURRENT_DIR / "episodes_final.csv"),
    }
    direct = json.loads((PPO_DIR / "training_diagnostics.json").read_text(encoding="utf-8"))
    current = final_episodes.sort_values("episode")
    comparison = {
        "scenario_compatible": True,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        "budget_note": (
            "Both stages request 100,000 agent decisions. Direct PPO's 200,064 "
            "collected steps are environment steps and agent decisions at once. "
            "The selling-only stage counts only the 48 weekly selling decisions; "
            "the wrapper adds four Sunday purchases per episode underneath them."
        ),
        "direct_ppo_saved_budget": {
            "actual_timesteps": int(direct["actual_timesteps"]),
            "n_updates": int(direct["n_updates"]),
            "agent_decisions_equal_environment_steps": True,
        },
        "curriculum_budget": budgets,
        "policies": {},
    }
    roles = {
        "threshold": "playable baseline",
        "dqn": "previously trained direct DQN",
        "ppo": "previously trained direct memoryless PPO",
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
        or env.obs_mode != "min"
        or tuple(env.observation_space.shape) != (18,)
        or int(env.action_space.n) != 5
        or env.risk_mode != "neutral"
        or env.auto_liquidate_last_slot
        or env._fixed_weeks is not None
    ):
        raise RuntimeError("L2 environment does not match the requested configuration")


def _assert_ppo(model: PPO) -> None:
    if (
        str(model.device) != "cpu"
        or int(model.n_envs) != 1
        or tuple(model.observation_space.shape) != (18,)
        or list(model.policy.net_arch) != [64, 64]
        or int(model.n_steps) != 128
        or int(model.batch_size) != 64
        or int(model.n_epochs) != 10
        or float(model.gamma) != 1.0
        or float(model.gae_lambda) != 0.95
        or float(model.ent_coef) != 0.0
        or float(model.vf_coef) != 0.5
        or abs(_schedule_value(model.learning_rate) - 3e-4) > 1e-12
        or abs(_schedule_value(model.clip_range) - 0.2) > 1e-12
    ):
        raise RuntimeError("PPO hyperparameters do not match the direct L2 run")


def _stage_diagnostics(
    name: str,
    model: PPO,
    trace: _Trace,
    *,
    requested: int,
    started_steps: int,
    updates_at_start: int,
    inner_steps: int,
    train_seconds: float,
    eval_seconds: float,
    phase1_note: str,
) -> dict:
    rewards = trace.episode_rewards
    recent = rewards[-100:]
    logged = _logged(model)
    entropy_loss = logged.get("train/entropy_loss")
    actual = int(model.num_timesteps) - started_steps
    return {
        "stage": name,
        "requested_agent_decisions": requested,
        "actual_agent_decisions": actual,
        "rollout_remainder_past_request": actual - requested,
        "underlying_environment_steps": inner_steps,
        "gradient_epochs": int(model._n_updates) - updates_at_start,
        "n_updates_end": int(model._n_updates),
        "completed_training_episodes": len(rewards),
        "mean_training_episode_reward": float(np.mean(rewards)) if rewards else None,
        "mean_last_100_training_episode_reward": float(np.mean(recent)) if recent else None,
        "sampled_phase1_actions": [int(count) for count in trace.sunday],
        "sampled_phase1_actions_by_week": trace.sunday_by_week.astype(int).tolist(),
        "sampled_phase1_note": phase1_note,
        "logged_metrics": logged,
        "entropy": None if entropy_loss is None else -entropy_loss,
        "training_seconds_excluding_checkpoints": train_seconds,
        "validation_eval_seconds": eval_seconds,
    }


def main() -> None:
    existing = [name for name in OUTPUTS if (OUT / name).exists()]
    if existing or (OUT / "checkpoints").exists():
        raise RuntimeError(f"refusing to overwrite existing outputs: {existing}")
    OUT.mkdir(parents=True, exist_ok=True)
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
    model = build_ppo(seller_train, seed=SEED)
    _assert_ppo(model)
    _write_json(
        OUT / "config.json",
        {
            "algorithm": "ppo_memoryless_curriculum",
            "level": "L2",
            "n_weeks": N_WEEKS,
            "obs_mode": "min",
            "observation_dimension": 18,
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
            "learning_rate": _schedule_value(model.learning_rate),
            "gamma": float(model.gamma),
            "gae_lambda": float(model.gae_lambda),
            "n_steps": int(model.n_steps),
            "batch_size": int(model.batch_size),
            "net_arch": list(model.policy.net_arch),
            "ent_coef": float(model.ent_coef),
            "n_epochs": int(model.n_epochs),
            "clip_range": _schedule_value(model.clip_range),
            "vf_coef": float(model.vf_coef),
            "loaded_l1_weights": False,
            "loaded_previous_ppo": False,
            "dataset": eval_set.name,
            "scenario_seed": int(eval_set.seed),
            "n_validation_episodes": N_EPISODES,
        },
    )
    print("CONFIG written", flush=True)
    results: dict[tuple[str, int], dict] = {}

    def evaluate_seller(current: PPO, steps: int, *, after_update: bool, milestones: list[int]) -> None:
        results[("seller", steps)] = _evaluate_selling(
            current, seller_eval, eval_set, steps, after_update=after_update, milestones=milestones
        )

    # The final milestone is scored after the save, so an evaluation error cannot
    # discard the trained weights. 0 and 50,000 stay inside the training loop.
    seller_trace = _Trace((0, 50_000), evaluate_seller)
    seller_started = time.perf_counter()
    model.learn(total_timesteps=STAGE_STEPS, callback=seller_trace, progress_bar=False)
    seller_elapsed = time.perf_counter() - seller_started
    seller_counter.restore()
    seller_agent = int(model.num_timesteps)
    if seller_agent < STAGE_STEPS or seller_agent % 128 != 0:
        raise RuntimeError(f"unexpected seller steps {seller_agent}")
    model.save(SELLER_PATH)
    print(f"SELLER saved {SELLER_PATH}", flush=True)
    seller_eval_during_learn = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "seller"
    )
    evaluate_seller(model, seller_agent, after_update=True, milestones=[STAGE_STEPS])
    seller_eval_seconds = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "seller"
    )
    stage1 = _stage_diagnostics(
        "selling_only",
        model,
        seller_trace,
        requested=STAGE_STEPS,
        started_steps=0,
        updates_at_start=0,
        inner_steps=seller_counter.n,
        train_seconds=seller_elapsed - seller_eval_during_learn,
        eval_seconds=seller_eval_seconds,
        phase1_note=(
            "These phase-1 counts are automatic wrapper purchases seen when a "
            "Saturday step returns the next Monday. They are not agent Sunday choices. "
            "The reset purchase is not included, because reset is not an agent step."
        ),
    )
    _write_json(OUT / "stage1_diagnostics.json", stage1)

    before_weights = policy_signature(model)
    before_optim = optimizer_signature(model)
    before_steps = int(model.num_timesteps)
    before_updates = int(model._n_updates)
    full_raw = make_train_env("L2")
    _assert_l2(full_raw)
    full_counter = _StepCounter(full_raw)
    transferred = PPO.load(SELLER_PATH, env=full_raw, device="cpu")
    _assert_ppo(transferred)
    transferred.rollout_buffer.reset()
    transfer = {
        "weight_match": policy_signature(transferred) == before_weights,
        "optimizer_match": optimizer_signature(transferred) == before_optim,
        "num_timesteps": int(transferred.num_timesteps),
        "num_timesteps_match": int(transferred.num_timesteps) == before_steps,
        "n_updates": int(transferred._n_updates),
        "n_updates_match": int(transferred._n_updates) == before_updates,
        "rollout_buffer_pos": int(transferred.rollout_buffer.pos),
        "rollout_buffer_full": bool(transferred.rollout_buffer.full),
        "last_obs_is_none": transferred._last_obs is None,
        "rng_note": (
            "PPO.load calls set_random_seed with the saved seed, so the "
            "pretraining random stream is not continued."
        ),
    }
    _write_json(OUT / "transfer.json", transfer)
    print(f"TRANSFER {json.dumps({k: transfer[k] for k in transfer if k != 'rng_note'})}", flush=True)
    if not (
        transfer["weight_match"]
        and transfer["optimizer_match"]
        and transfer["num_timesteps_match"]
        and transfer["n_updates_match"]
        and transfer["rollout_buffer_pos"] == 0
        and transfer["rollout_buffer_full"] is False
        and transfer["last_obs_is_none"]
    ):
        raise RuntimeError("transfer did not preserve weights, optimizer, counters, and an empty buffer")

    results[("full", before_steps)] = _evaluate_full(
        transferred,
        full_eval,
        eval_set,
        before_steps,
        after_update=True,
        milestones=[STAGE_STEPS],
        stage="full_before_finetune",
    )
    def evaluate_full(current: PPO, steps: int, *, after_update: bool, milestones: list[int]) -> None:
        results[("full", steps)] = _evaluate_full(
            current,
            full_eval,
            eval_set,
            steps,
            after_update=after_update,
            milestones=milestones,
            stage="full",
        )

    finetune_trace = _Trace((before_steps + 50_000,), evaluate_full)
    finetune_started = time.perf_counter()
    transferred.learn(
        total_timesteps=STAGE_STEPS,
        callback=finetune_trace,
        progress_bar=False,
        reset_num_timesteps=False,
    )
    finetune_elapsed = time.perf_counter() - finetune_started
    full_counter.restore()
    final_steps = int(transferred.num_timesteps)
    additional = final_steps - before_steps
    if additional < STAGE_STEPS or additional % 128 != 0:
        raise RuntimeError(f"unexpected fine-tuning steps {additional}")
    transferred.save(FINAL_PATH)
    print(f"FINAL saved {FINAL_PATH}", flush=True)
    full_eval_during_learn = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full"
    )
    evaluate_full(transferred, final_steps, after_update=True, milestones=[before_steps + STAGE_STEPS])
    final = results[("full", final_steps)]
    loaded = PPO.load(FINAL_PATH, device="cpu")
    loaded_actions: list[int] = []
    for weeks in eval_set.episodes():
        obs, info = full_eval.reset(options={"weeks": weeks})
        policy = PPOPolicy(loaded)
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            loaded_actions.append(action)
            obs, _reward, terminated, truncated, info = full_eval.step(action)
    match = loaded_actions == final["actions"]
    _write_json(
        OUT / "save_load_check.json",
        {"match": match, "n_actions": len(final["actions"]), "path": str(FINAL_PATH)},
    )
    if not match:
        raise RuntimeError("loaded final model actions do not match the in-memory model")

    full_eval_seconds = sum(
        item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full"
    )
    pre_finetune_eval = results[("full", before_steps)]["payload"]["eval_seconds"]
    during_finetune_eval = full_eval_seconds - pre_finetune_eval
    in_loop_finetune_eval = full_eval_during_learn - pre_finetune_eval
    stage2 = _stage_diagnostics(
        "unrestricted_finetune",
        transferred,
        finetune_trace,
        requested=STAGE_STEPS,
        started_steps=before_steps,
        updates_at_start=before_updates,
        inner_steps=full_counter.n,
        train_seconds=finetune_elapsed - in_loop_finetune_eval,
        eval_seconds=during_finetune_eval,
        phase1_note=(
            "These are Sunday actions sampled by the unrestricted policy during "
            "fine-tuning. The observation returned with phase 1 is the Monday "
            "after that purchase."
        ),
    )
    budgets = {
        "stage1_agent_decisions": stage1["actual_agent_decisions"],
        "stage1_underlying_environment_steps": stage1["underlying_environment_steps"],
        "stage1_gradient_epochs": stage1["gradient_epochs"],
        "stage2_agent_decisions": stage2["actual_agent_decisions"],
        "stage2_underlying_environment_steps": stage2["underlying_environment_steps"],
        "stage2_gradient_epochs": stage2["gradient_epochs"],
        "total_agent_decisions": stage1["actual_agent_decisions"] + stage2["actual_agent_decisions"],
        "total_underlying_environment_steps": stage1["underlying_environment_steps"]
        + stage2["underlying_environment_steps"],
        "total_gradient_epochs": stage1["gradient_epochs"] + stage2["gradient_epochs"],
    }
    diagnostics = {"stage1": stage1, "stage2": stage2, "budgets": budgets}
    _write_json(OUT / "training_diagnostics.json", diagnostics)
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
        f"TRAIN_DONE seller_steps={seller_agent} seller_env_steps={seller_counter.n} "
        f"full_additional={additional} full_env_steps={full_counter.n} "
        f"updates={int(transferred._n_updates)} "
        f"no_purchase={final['payload']['metrics']['mean_purchase_frequency'] == 0.0}",
        flush=True,
    )
    for name, item in comparison["policies"].items():
        print(
            f"COMPARE {name} gap={item['curriculum_minus_baseline_mean_terminal_wealth']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
