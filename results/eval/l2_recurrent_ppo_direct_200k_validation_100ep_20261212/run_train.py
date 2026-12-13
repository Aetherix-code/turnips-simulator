"""Direct L2 Recurrent PPO. One run, seed 42, no L1 weights.

SB3 collects full rollouts of 128 steps, so a request of 200,000 steps finishes
on the next rollout boundary. Checkpoints are taken there, after the gradient
update. Evaluation uses a separate environment and the recurrent adapter, which
keeps its own LSTM state.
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
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.ppo import TRAIN_METRIC_KEYS, due_milestones, make_train_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.rollout import RECORD_FIELDS

OUT = Path(__file__).resolve().parent
BASELINE_DIR = (
    Path(__file__).resolve().parents[1] / "l2_episode_metrics_validation_100ep_20261212"
)
DQN_DIR = Path(__file__).resolve().parents[1] / "l2_dqn_direct_200k_validation_100ep_20261212"
PPO_DIR = Path(__file__).resolve().parents[1] / "l2_ppo_direct_200k_validation_100ep_20261212"
MODEL_PATH = OUT / "ppo_l2_recurrent_direct_200k_seed42"
TIMESTEPS = 200_000
SEED = 42
MILESTONES = (0, 50_000, 100_000, 150_000, 200_000)
N_EPISODES = 100
N_WEEKS = 4
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "ppo": 115_000.0,
    "hindsight_full_buy": 1_542_151.18,
}
OUTPUTS = (
    "config.json",
    "training_diagnostics.json",
    "episodes_final.csv",
    "comparison.json",
    "runtime.json",
    "save_load_check.json",
    "recurrent_state_check.json",
    "ppo_l2_recurrent_direct_200k_seed42.zip",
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


def _logged_metrics(model: RecurrentPPO) -> dict[str, float]:
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    values = logger.name_to_value
    return {key: float(values[key]) for key in TRAIN_METRIC_KEYS if key in values}


def _buffer_state(model: RecurrentPPO) -> tuple[int, bool]:
    buffer = model.rollout_buffer
    return int(buffer.pos), bool(buffer.full)


def _clone_lstm(model: RecurrentPPO):
    state = model._last_lstm_states
    if state is None:
        return None
    return (
        tuple(tensor.detach().clone() for tensor in state.pi),
        tuple(tensor.detach().clone() for tensor in state.vf),
    )


def _same_lstm(model: RecurrentPPO, cloned) -> bool:
    state = model._last_lstm_states
    if cloned is None:
        return state is None
    current = (tuple(state.pi), tuple(state.vf))
    for left_pair, right_pair in zip(current, cloned, strict=True):
        for left, right in zip(left_pair, right_pair, strict=True):
            if left.shape != right.shape or not torch.equal(left, right):
                return False
    return True


def _copy_state(state):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(_copy_state(part) for part in state)
    return np.array(state, copy=True)


def _same_state(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return all(np.array_equal(a, b) for a, b in zip(_flat(left), _flat(right), strict=True))


def _flat(state) -> list[np.ndarray]:
    if isinstance(state, tuple):
        arrays: list[np.ndarray] = []
        for part in state:
            arrays.extend(_flat(part))
        return arrays
    return [np.asarray(state)]


def _sunday_probability(model: RecurrentPPO, policy: RecurrentPPOPolicy, obs: np.ndarray) -> np.ndarray:
    """Categorical probabilities from the adapter's current actor state. No sampling."""
    tensor, _vectorized = model.policy.obs_to_tensor(np.asarray(obs))
    layers, _one, hidden = model.policy.lstm_hidden_state_shape
    if policy._state is None:
        zeros = torch.zeros((layers, int(tensor.shape[0]), hidden), device=model.device)
        states = (zeros, torch.zeros_like(zeros))
    else:
        states = (
            torch.as_tensor(policy._state[0], dtype=torch.float32, device=model.device),
            torch.as_tensor(policy._state[1], dtype=torch.float32, device=model.device),
        )
    episode_starts = torch.tensor(
        [bool(policy._episode_start)], dtype=torch.float32, device=model.device
    )
    with torch.no_grad():
        distribution, _new_state = model.policy.get_distribution(tensor, states, episode_starts)
        probabilities = distribution.distribution.probs
    return probabilities.detach().cpu().numpy()[0]


def _verify_recurrent_adapter(model: RecurrentPPO, eval_env, weeks) -> dict:
    """One fixed episode. Weekly boundaries keep the actor state; reset clears it."""
    recorded: list[dict] = []
    try:
        obs, info = eval_env.reset(options={"weeks": weeks})
        policy = RecurrentPPOPolicy(model, trace=recorded)
        policy.reset(info)
        phases: list[int] = []
        week_indexes: list[int] = []
        terminated = truncated = False
        while not (terminated or truncated):
            phases.append(int(info["state"]["phase"]))
            week_indexes.append(int(info["state"]["week_index"]))
            action = policy.act(obs, info)
            obs, _reward, terminated, truncated, info = eval_env.step(action)
        if len(recorded) != 52:
            raise RuntimeError(f"expected 52 decisions, recorded {len(recorded)}")
        boundaries = []
        for index, week_index in ((13, 1), (26, 2), (39, 3)):
            flat = np.concatenate([part.ravel() for part in _flat(recorded[index]["in_state"])])
            boundaries.append(
                {
                    "decision_index": index,
                    "week_index": week_index,
                    "phase": int(phases[index]),
                    "episode_start": bool(recorded[index]["episode_start"][0]),
                    "state_matches_previous_output": _same_state(
                        recorded[index]["in_state"], recorded[index - 1]["out_state"]
                    ),
                    "state_is_nonzero": bool(not np.allclose(flat, 0.0)),
                }
            )
        obs, info = eval_env.reset(options={"weeks": weeks})
        policy.reset(info)
        probe = RecurrentPPOPolicy(model)
        probe.reset(info)
        first_probability = _sunday_probability(model, probe, obs)
        policy.act(obs, info)
    finally:
        later_false = all(not bool(call["episode_start"][0]) for call in recorded[1:52])
    report = {
        "n_decisions": len(recorded) - 1,
        "first_episode_start": bool(recorded[0]["episode_start"][0]),
        "first_in_state_is_none": recorded[0]["in_state"] is None,
        "internal_steps_do_not_reset": later_false,
        "boundaries": boundaries,
        "next_episode_resets": bool(recorded[-1]["episode_start"][0])
        and recorded[-1]["in_state"] is None,
        "week0_probability_sums_to_one": bool(np.isclose(first_probability.sum(), 1.0)),
        "adapter": "RecurrentPPOPolicy",
    }
    ok = (
        report["n_decisions"] == 52
        and report["first_episode_start"]
        and report["first_in_state_is_none"]
        and report["internal_steps_do_not_reset"]
        and report["next_episode_resets"]
        and report["week0_probability_sums_to_one"]
        and all(
            item["phase"] == 0
            and item["episode_start"] is False
            and item["state_matches_previous_output"]
            and item["state_is_nonzero"]
            for item in boundaries
        )
    )
    report["passed"] = ok
    if not ok:
        raise RuntimeError(f"recurrent state check failed: {report}")
    return report


def _evaluate(
    model: RecurrentPPO,
    eval_env,
    eval_set,
    steps: int,
    *,
    after_update: bool,
    requested_milestone: list[int],
) -> dict:
    timesteps = int(model.num_timesteps)
    updates = int(model._n_updates)
    buffer_state = _buffer_state(model)
    lstm_state = _clone_lstm(model)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    training = bool(model.policy.training)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        sunday = np.zeros(5, dtype=int)
        sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
        probability_sums = np.zeros((N_WEEKS, 5), dtype=np.float64)
        probability_counts = np.zeros(N_WEEKS, dtype=int)
        actions: list[int] = []
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = eval_env.reset(options={"weeks": weeks})
            policy = RecurrentPPOPolicy(model)
            policy.reset(info)
            terminated = truncated = False
            while not (terminated or truncated):
                phase = int(info["state"]["phase"])
                week_index = int(info["state"]["week_index"])
                if phase == 0:
                    probs = _sunday_probability(model, policy, obs)
                    probability_sums[week_index] += probs
                    probability_counts[week_index] += 1
                action = int(policy.act(obs, info))
                actions.append(action)
                if phase == 0:
                    sunday[action] += 1
                    sunday_by_week[week_index, action] += 1
                obs, _reward, terminated, truncated, info = eval_env.step(action)
            if truncated or not terminated or len(eval_env.week_log) != N_WEEKS:
                raise RuntimeError(f"episode {index} did not finish as four weeks")
            for record in eval_env.week_log:
                row = {"policy": "ppo_recurrent", "episode": index}
                row.update({field: record[field] for field in RECORD_FIELDS})
                rows.append(row)
        if not np.all(probability_counts == N_EPISODES):
            raise RuntimeError(f"Sunday counts by week are {probability_counts.tolist()}")
        mean_probabilities = (probability_sums / probability_counts[:, None]).tolist()
        episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        model.policy.set_training_mode(training)
    training_lstm_unchanged = _same_lstm(model, lstm_state)
    buffer_unchanged = _buffer_state(model) == buffer_state
    counters_unchanged = int(model.num_timesteps) == timesteps and int(model._n_updates) == updates
    if not (training_lstm_unchanged and buffer_unchanged and counters_unchanged):
        raise RuntimeError("evaluation changed training LSTM state, rollout buffer, or counters")
    payload = {
        "steps": steps,
        "requested_milestone": requested_milestone,
        "after_gradient_update": after_update,
        "n_updates": updates,
        "untrained": steps == 0,
        "eval_seconds": time.perf_counter() - started,
        "metrics": summary,
        "sunday_actions": [int(count) for count in sunday],
        "sunday_actions_by_week": sunday_by_week.astype(int).tolist(),
        "mean_sunday_action_probabilities_by_week": mean_probabilities,
        "probability_note": (
            "Mean categorical probabilities at each Sunday from the adapter's "
            "carried actor state. Week 0 starts from a reset state. Later weeks "
            "do not. Deterministic actions are the mode."
        ),
        "n_validation_episodes": N_EPISODES,
        "rollout_buffer_unchanged": True,
        "training_lstm_unchanged": True,
        "no_purchase": summary["mean_purchase_frequency"] == 0.0,
    }
    tag = f"{steps:06d}"
    episodes.to_csv(OUT / "checkpoints" / f"episodes_{tag}.csv", index=False)
    _write_json(OUT / "checkpoints" / f"step_{tag}.json", payload)
    print(
        f"CHECKPOINT steps={steps} after_update={after_update} "
        f"mean_wealth={summary['mean_terminal_wealth']:.1f} "
        f"median_wealth={summary['median_terminal_wealth']:.1f} "
        f"sd_wealth={summary['sd_terminal_wealth']:.1f} "
        f"mean_profit={summary['mean_trading_profit']:.1f} "
        f"losing={summary['losing_episode_share']:.3f} "
        f"cvar_wealth={summary['cvar5_terminal_wealth']:.1f} "
        f"buy_freq={summary['mean_purchase_frequency']:.3f} "
        f"buy_frac={summary['mean_purchase_fraction']:.4f} "
        f"spoiled={summary['mean_spoiled']:.2f} "
        f"sunday={payload['sunday_actions']} "
        f"seconds={payload['eval_seconds']:.1f}",
        flush=True,
    )
    return {"payload": payload, "actions": actions, "episodes": episodes}


class _Trace(BaseCallback):
    """Record training Sundays and evaluate after each due rollout update."""

    def __init__(self, evaluate) -> None:
        super().__init__(verbose=0)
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
                week_index = int(info["week_index"])
                if 0 <= action < 5 and 0 <= week_index < N_WEEKS:
                    self.sunday[action] += 1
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
        self._eval_due(after_update=int(self.model.num_timesteps) > 0)

    def _on_training_end(self) -> None:
        self._eval_due(after_update=True)

    def _eval_due(self, *, after_update: bool) -> None:
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, MILESTONES, self.done)
        if not due:
            return
        self.done.update(due)
        self._evaluate(
            self.model,
            steps,
            after_update=after_update,
            requested_milestone=[int(milestone) for milestone in due],
        )


def _config_payload(model: RecurrentPPO, eval_set) -> dict:
    critic = model.policy.lstm_critic
    return {
        "algorithm": "recurrent_ppo",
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
        "device": str(model.device),
        "n_envs": int(model.n_envs),
        "requested_timesteps": TIMESTEPS,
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
        "lstm_hidden_size": int(model.policy.lstm_actor.hidden_size),
        "n_lstm_layers": int(model.policy.lstm_actor.num_layers),
        "shared_lstm": bool(model.policy.shared_lstm),
        "enable_critic_lstm": bool(model.policy.enable_critic_lstm),
        "critic_lstm": critic is not None,
        "max_grad_norm": float(model.max_grad_norm),
        "normalize_advantage": bool(model.normalize_advantage),
        "clip_range_vf": None if model.clip_range_vf is None else _schedule_value(model.clip_range_vf),
        "target_kl": model.target_kl,
        "dataset": eval_set.name,
        "scenario_seed": int(eval_set.seed),
        "n_validation_episodes": N_EPISODES,
        "loaded_l1_weights": False,
        "curriculum": False,
    }


def _saved_summary(frame: pd.DataFrame, name: str, reference: float) -> dict:
    chosen = frame[frame["policy"] == name].sort_values("episode")
    if chosen["episode"].tolist() != list(range(N_EPISODES)):
        raise RuntimeError(f"{name} episodes are not 0..{N_EPISODES - 1}")
    summary = summarize_episodes(chosen)
    mean_wealth = float(summary["mean_terminal_wealth"])
    if abs(mean_wealth - reference) > 0.05:
        raise RuntimeError(f"{name} saved mean {mean_wealth} does not match {reference}")
    return {key: _plain(value) for key, value in summary.items()}


def _compare(final_episodes: pd.DataFrame) -> dict:
    meta = json.loads((BASELINE_DIR / "metadata.json").read_text(encoding="utf-8"))
    dqn_config = json.loads((DQN_DIR / "config.json").read_text(encoding="utf-8"))
    ppo_config = json.loads((PPO_DIR / "config.json").read_text(encoding="utf-8"))
    if (
        meta.get("dataset") != "validation_L2_4w"
        or int(meta.get("scenario_seed")) != 200_004
        or int(meta.get("n_episodes")) != N_EPISODES
        or int(meta.get("n_weeks")) != N_WEEKS
        or dqn_config.get("dataset") != "validation_L2_4w"
        or int(dqn_config.get("scenario_seed")) != 200_004
        or ppo_config.get("dataset") != "validation_L2_4w"
        or int(ppo_config.get("scenario_seed")) != 200_004
    ):
        raise RuntimeError("saved baselines are not the same 100 validation episodes")
    saved = pd.read_csv(BASELINE_DIR / "episodes.csv")
    dqn = pd.read_csv(DQN_DIR / "episodes_final.csv")
    ppo = pd.read_csv(PPO_DIR / "episodes_final.csv")
    current = final_episodes.sort_values("episode")
    if current["episode"].tolist() != list(range(N_EPISODES)):
        raise RuntimeError("Recurrent PPO validation episodes are not 0..99")
    frames = {
        "threshold": saved,
        "hindsight_full_buy": saved,
        "dqn": dqn,
        "ppo": ppo,
    }
    roles = {
        "threshold": "playable baseline",
        "dqn": "previously trained direct DQN on the same episodes",
        "ppo": "previously trained direct memoryless PPO on the same episodes",
        "hindsight_full_buy": "privileged reference",
    }
    comparison = {
        "scenario_compatible": True,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        "policies": {},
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
            "recurrent_ppo_minus_baseline_mean_terminal_wealth": float(difference.mean()),
            "role": roles[name],
        }
    return comparison


def _episode_actions(model: RecurrentPPO, eval_env, weeks) -> list[int]:
    obs, info = eval_env.reset(options={"weeks": weeks})
    policy = RecurrentPPOPolicy(model)
    policy.reset(info)
    actions: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy.act(obs, info))
        actions.append(action)
        obs, _reward, terminated, truncated, info = eval_env.step(action)
    return actions


def main() -> None:
    existing = [name for name in OUTPUTS if (OUT / name).exists()]
    if existing or (OUT / "checkpoints").exists():
        raise RuntimeError(f"refusing to overwrite existing outputs: {existing}")
    OUT.mkdir(parents=True, exist_ok=True)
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
        or train_env.obs_mode != "min"
        or tuple(train_env.observation_space.shape) != (18,)
        or int(train_env.action_space.n) != 5
        or train_env.risk_mode != "neutral"
        or train_env.auto_liquidate_last_slot
        or train_env._fixed_weeks is not None
    ):
        raise RuntimeError("L2 training environment does not match the requested configuration")
    model = build_recurrent_ppo(train_env, seed=SEED)
    critic = model.policy.lstm_critic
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
        or int(model.policy.lstm_actor.hidden_size) != 64
        or int(model.policy.lstm_actor.num_layers) != 1
        or critic is None
        or int(critic.hidden_size) != 64
        or int(critic.num_layers) != 1
        or bool(model.policy.shared_lstm)
        or not bool(model.policy.enable_critic_lstm)
    ):
        raise RuntimeError("Recurrent PPO hyperparameters do not match the provisional configuration")
    state_report = _verify_recurrent_adapter(model, eval_env, eval_set.episode(0))
    _write_json(OUT / "config.json", _config_payload(model, eval_set))
    print("CONFIG written", flush=True)
    (OUT / "checkpoints").mkdir()
    _write_json(OUT / "recurrent_state_check.json", state_report)
    print("RECURRENT_STATE passed", flush=True)

    results: dict[int, dict] = {}

    def evaluate(current, steps: int, *, after_update: bool, requested_milestone: list[int]) -> dict:
        results[steps] = _evaluate(
            current,
            eval_env,
            eval_set,
            steps,
            after_update=after_update,
            requested_milestone=requested_milestone,
        )
        return results[steps]

    trace = _Trace(evaluate)
    train_started = time.perf_counter()
    model.learn(total_timesteps=TIMESTEPS, callback=trace, progress_bar=False)
    train_elapsed = time.perf_counter() - train_started
    actual = int(model.num_timesteps)
    if actual < TIMESTEPS or actual % int(model.n_steps) != 0:
        raise RuntimeError(f"unexpected collected steps {actual}")
    if 200_000 not in trace.done or 0 not in trace.done:
        raise RuntimeError(f"missing checkpoints: {sorted(trace.done)}")
    save_recurrent_ppo(model, MODEL_PATH)
    print(f"MODEL saved {MODEL_PATH}", flush=True)

    final = results[actual]
    loaded = load_recurrent_ppo(MODEL_PATH)
    loaded_actions: list[int] = []
    for weeks in eval_set.episodes():
        loaded_actions.extend(_episode_actions(loaded, eval_env, weeks))
    save_load_match = loaded_actions == final["actions"]
    _write_json(
        OUT / "save_load_check.json",
        {
            "match": save_load_match,
            "n_actions": len(final["actions"]),
            "fresh_recurrent_state_each_episode": True,
            "path": str(MODEL_PATH),
        },
    )
    if not save_load_match:
        raise RuntimeError("loaded model actions do not match the final in-memory model")

    rewards = trace.episode_rewards
    recent = rewards[-100:]
    logged = _logged_metrics(model)
    entropy_loss = logged.get("train/entropy_loss")
    eval_seconds = sum(item["payload"]["eval_seconds"] for item in results.values())
    diagnostics = {
        "requested_timesteps": TIMESTEPS,
        "actual_timesteps": actual,
        "rollout_remainder_past_request": actual - TIMESTEPS,
        "rollout_length": int(model.n_steps),
        "completed_training_episodes": len(rewards),
        "mean_training_episode_reward": float(np.mean(rewards)) if rewards else None,
        "mean_last_100_training_episode_reward": float(np.mean(recent)) if recent else None,
        "train_sunday_actions": [int(count) for count in trace.sunday],
        "train_sunday_actions_by_week": trace.sunday_by_week.astype(int).tolist(),
        "n_updates": int(model._n_updates),
        "logged_metrics": logged,
        "entropy": None if entropy_loss is None else -entropy_loss,
        "entropy_note": (
            "The logged train/entropy_loss is the negation of the categorical "
            "entropy. entropy above is that negation undone, from the last update."
        ),
        "learn_wall_seconds_including_checkpoints": train_elapsed,
        "validation_eval_seconds": eval_seconds,
        "training_seconds_excluding_checkpoints": train_elapsed - eval_seconds,
        "checkpoint_timing": (
            "Step 0 is evaluated at the first rollout start, before any "
            "collection or gradient update. Later checkpoints are evaluated "
            "at the first rollout boundary at or beyond the requested step, "
            "after train() has consumed that rollout."
        ),
        "final_no_purchase": bool(final["payload"]["no_purchase"]),
    }
    _write_json(OUT / "training_diagnostics.json", diagnostics)
    final["episodes"].to_csv(OUT / "episodes_final.csv", index=False)
    comparison = _compare(final["episodes"])
    _write_json(OUT / "comparison.json", comparison)
    runtime = {
        "wall_seconds": time.perf_counter() - wall_started,
        "training_seconds_excluding_checkpoints": diagnostics[
            "training_seconds_excluding_checkpoints"
        ],
        "validation_eval_seconds": eval_seconds,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "torch": version("torch"),
            "stable_baselines3": version("stable_baselines3"),
            "sb3_contrib": version("sb3-contrib"),
        },
        "test_split_accessed": False,
        "rl_models_loaded_before_training": False,
    }
    _write_json(OUT / "runtime.json", runtime)
    print(
        f"TRAIN_DONE steps={actual} remainder={actual - TIMESTEPS} "
        f"episodes={len(rewards)} "
        f"train_seconds={diagnostics['training_seconds_excluding_checkpoints']:.1f} "
        f"eval_seconds={eval_seconds:.1f} "
        f"no_purchase={final['payload']['no_purchase']}",
        flush=True,
    )
    for name, item in comparison["policies"].items():
        print(
            f"COMPARE {name} gap={item['recurrent_ppo_minus_baseline_mean_terminal_wealth']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
