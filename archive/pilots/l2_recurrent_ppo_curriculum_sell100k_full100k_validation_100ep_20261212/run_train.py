"""L2 Recurrent PPO curriculum. Seed 42. One run of two stages.

Stage 1 trains on SellingOnlyEnv for 100,000 requested agent decisions.
Stage 2 loads that seller onto unrestricted L2 with the L1 transfer:
weights, both LSTMs, Adam, and the step and update counters stay; the LSTM
memory, episode flag, and rollout buffer start clean. Each stage ends on a
128-step rollout boundary.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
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
from turnip.agents.ppo_recurrent_curriculum import (
    load_for_transfer,
    lstm_state_is_zero,
    optimizer_matches,
    policy_matches,
    prepare_continuation,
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
CURRICULUM_DQN_DIR = ROOT / "l2_dqn_curriculum_sell100k_full100k_validation_100ep_20261212"
PPO_DIR = ROOT / "l2_ppo_direct_200k_validation_100ep_20261212"
CURRICULUM_PPO_DIR = ROOT / "l2_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
RECURRENT_DIR = ROOT / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
SELLER_PATH = OUT / "ppo_l2_recurrent_curriculum_seller_100k_seed42"
FINAL_PATH = OUT / "ppo_l2_recurrent_curriculum_full_100k_seed42"
LOG_PATH = OUT / "training.log"
STAGE_STEPS = 100_000
SEED = 42
N_EPISODES = 100
N_WEEKS = 4
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "dqn_curriculum": 349_364.85,
    "ppo": 115_000.0,
    "ppo_curriculum": 115_000.0,
    "ppo_recurrent": 461_622.41,
    "hindsight_full_buy": 1_542_151.18,
}
OUTPUTS = (
    "config.json",
    "training.log",
    "recurrent_state_check.json",
    "stage1_diagnostics.json",
    "transfer.json",
    "continuation_first_step.json",
    "training_diagnostics.json",
    "episodes_final.csv",
    "comparison.json",
    "runtime.json",
    "save_load_check.json",
    "ppo_l2_recurrent_curriculum_seller_100k_seed42.zip",
    "ppo_l2_recurrent_curriculum_full_100k_seed42.zip",
)
_LOG = None


def _log(message: str) -> None:
    print(message, flush=True)
    if _LOG is None:
        return
    _LOG.write(message + "\n")
    _LOG.flush()
    os.fsync(_LOG.fileno())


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


def _other_training_processes() -> list[str]:
    completed = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
            "ForEach-Object { \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.CommandLine)\" }",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "could not list python processes")
    me = os.getpid()
    parent = os.getppid()
    rows: list[tuple[int, int, str]] = []
    for line in completed.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            continue
        rows.append((int(parts[0]), int(parts[1]), parts[2]))
    own = {me, parent}
    own.update(pid for pid, process_parent, _command in rows if process_parent in own)
    return [
        f"{pid}\t{command}"
        for pid, _process_parent, command in rows
        if "run_train.py" in command and pid not in own
    ]


class _StepCounter:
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


def _buffer_state(model: RecurrentPPO) -> tuple[int, bool]:
    buffer = model.rollout_buffer
    return int(buffer.pos), bool(buffer.full)


def _copy_state(state):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(_copy_state(part) for part in state)
    return np.array(state, copy=True)


def _flat(state) -> list[np.ndarray]:
    if isinstance(state, tuple):
        arrays: list[np.ndarray] = []
        for part in state:
            arrays.extend(_flat(part))
        return arrays
    return [np.asarray(state)]


def _same_state(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return all(np.array_equal(a, b) for a, b in zip(_flat(left), _flat(right), strict=True))


def _capture(model: RecurrentPPO) -> dict:
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(model._n_updates),
        "buffer": _buffer_state(model),
        "lstm": _clone_lstm(model),
        "training": bool(model.policy.training),
    }


def _restore(model: RecurrentPPO, snap: dict) -> None:
    random.setstate(snap["random"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch"])
    model.policy.set_training_mode(snap["training"])


def _unchanged(model: RecurrentPPO, snap: dict) -> bool:
    return (
        int(model.num_timesteps) == snap["num_timesteps"]
        and int(model._n_updates) == snap["n_updates"]
        and _buffer_state(model) == snap["buffer"]
        and _same_lstm(model, snap["lstm"])
    )


def _sunday_probability(model: RecurrentPPO, policy: RecurrentPPOPolicy, obs: np.ndarray) -> np.ndarray:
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


def _rows_from_log(env: TurnipEnv, episode: int, policy: str) -> list[dict]:
    rows = []
    for record in env.week_log:
        row = {"policy": policy, "episode": episode}
        row.update({field: record[field] for field in RECORD_FIELDS})
        rows.append(row)
    return rows


def _logged(model: RecurrentPPO) -> dict[str, float]:
    logger = getattr(model, "_logger", None)
    if logger is None:
        return {}
    values = logger.name_to_value
    return {key: float(values[key]) for key in TRAIN_METRIC_KEYS if key in values}


def _verify_episode(model: RecurrentPPO, env, weeks, *, expected_decisions: int, boundaries: tuple[tuple[int, int, int], ...]) -> dict:
    recorded: list[dict] = []
    snap = _capture(model)
    try:
        obs, info = env.reset(options={"weeks": weeks})
        policy = RecurrentPPOPolicy(model, trace=recorded)
        policy.reset(info)
        phases: list[int] = []
        week_indexes: list[int] = []
        terminated = truncated = False
        while not (terminated or truncated):
            phases.append(int(info["state"]["phase"]))
            week_indexes.append(int(info["state"]["week_index"]))
            action = policy.act(obs, info)
            obs, _reward, terminated, truncated, info = env.step(action)
        found = []
        for index, week_index, phase in boundaries:
            flat = np.concatenate([part.ravel() for part in _flat(recorded[index]["in_state"])])
            found.append(
                {
                    "decision_index": index,
                    "week_index": week_index,
                    "phase": int(phases[index]),
                    "expected_phase": phase,
                    "episode_start": bool(recorded[index]["episode_start"][0]),
                    "state_matches_previous_output": _same_state(
                        recorded[index]["in_state"], recorded[index - 1]["out_state"]
                    ),
                    "state_is_nonzero": bool(not np.allclose(flat, 0.0)),
                }
            )
        obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        policy.act(obs, info)
    finally:
        _restore(model, snap)
    report = {
        "decisions_in_first_episode": expected_decisions,
        "recorded_calls": len(recorded),
        "first_episode_start": bool(recorded[0]["episode_start"][0]),
        "first_in_state_is_none": recorded[0]["in_state"] is None,
        "later_calls_do_not_reset": all(
            not bool(call["episode_start"][0]) for call in recorded[1:expected_decisions]
        ),
        "boundaries": found,
        "next_episode_resets": bool(recorded[-1]["episode_start"][0]) and recorded[-1]["in_state"] is None,
        "training_state_unchanged": _unchanged(model, snap),
        "adapter": "RecurrentPPOPolicy",
    }
    report["passed"] = bool(
        len(recorded) == expected_decisions + 1
        and report["first_episode_start"]
        and report["first_in_state_is_none"]
        and report["later_calls_do_not_reset"]
        and report["next_episode_resets"]
        and report["training_state_unchanged"]
        and all(
            item["phase"] == item["expected_phase"]
            and item["episode_start"] is False
            and item["state_matches_previous_output"]
            and item["state_is_nonzero"]
            for item in found
        )
    )
    return report


def _finish_payload(steps, *, stage, after_update, milestones, summary, sunday, sunday_by_week, probabilities, automatic, seconds, episodes, extra=None) -> dict:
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
    if extra:
        payload.update(extra)
    tag = f"{stage}_{steps:06d}"
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    episodes.to_csv(OUT / "checkpoints" / f"episodes_{tag}.csv", index=False)
    _write_json(OUT / "checkpoints" / f"step_{tag}.json", payload)
    _log(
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
        f"sunday={sunday} seconds={seconds:.1f}"
    )
    return payload


def _evaluate_selling(model, env, eval_set, steps, *, after_update, milestones) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = env.reset(options={"weeks": weeks})
            policy = RecurrentPPOPolicy(model)
            policy.reset(info)
            terminated = truncated = False
            while not (terminated or truncated):
                if "privileged" in info:
                    raise RuntimeError("selling evaluation exposed privileged info")
                action = int(policy.act(obs, info))
                obs, _reward, terminated, truncated, info = env.step(action)
            if truncated or not terminated or len(env.week_log) != N_WEEKS:
                raise RuntimeError(f"selling episode {index} did not finish as four weeks")
            rows.extend(_rows_from_log(env.unwrapped, index, "ppo_recurrent_curriculum_seller"))
        frame = pd.DataFrame(rows)
        for record in frame.itertuples(index=False):
            if int(record.bought) != int(record.wealth_start) // int(record.base):
                raise RuntimeError("a selling-only week did not buy the action-4 quantity")
        episodes = aggregate_episodes(frame, n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("selling evaluation changed training recurrent state")
    sunday = [0, 0, 0, 0, N_EPISODES * N_WEEKS]
    by_week = [[0, 0, 0, 0, N_EPISODES] for _ in range(N_WEEKS)]
    return {
        "payload": _finish_payload(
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
            extra={
                "note": (
                    "Sunday action 4 is executed by SellingOnlyEnv. "
                    "The counts are automatic purchases, not network choices."
                )
            },
        ),
        "episodes": episodes,
    }


def _evaluate_full(model, env, eval_set, steps, *, after_update, milestones, stage) -> dict:
    snap = _capture(model)
    started = time.perf_counter()
    try:
        rows: list[dict] = []
        actions: list[int] = []
        sunday = np.zeros(5, dtype=int)
        sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
        probability_sums = np.zeros((N_WEEKS, 5), dtype=np.float64)
        probability_counts = np.zeros(N_WEEKS, dtype=int)
        for index, weeks in enumerate(eval_set.episodes()):
            obs, info = env.reset(options={"weeks": weeks})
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
                obs, _reward, terminated, truncated, info = env.step(action)
            if truncated or not terminated or len(env.week_log) != N_WEEKS:
                raise RuntimeError(f"unrestricted episode {index} did not finish as four weeks")
            rows.extend(_rows_from_log(env, index, "ppo_recurrent_curriculum"))
        if not np.all(probability_counts == N_EPISODES):
            raise RuntimeError(f"Sunday counts by week are {probability_counts.tolist()}")
        mean_probabilities = (probability_sums / probability_counts[:, None]).tolist()
        episodes = aggregate_episodes(pd.DataFrame(rows), n_weeks=N_WEEKS)
        summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    finally:
        _restore(model, snap)
    if not _unchanged(model, snap):
        raise RuntimeError("unrestricted evaluation changed training recurrent state")
    return {
        "payload": _finish_payload(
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
            extra={
                "probability_note": (
                    "Probabilities use the evaluation adapter's own actor state. "
                    "Week 0 starts from a reset state. Later weeks keep the state. "
                    "This state is not the training LSTM."
                )
            },
        ),
        "actions": actions,
        "episodes": episodes,
    }


class _Trace(BaseCallback):
    def __init__(self, milestones, evaluate, *, stage_name: str, record_first_start: bool) -> None:
        super().__init__(verbose=0)
        self._milestones = milestones
        self._evaluate = evaluate
        self.stage_name = stage_name
        self.record_first_start = record_first_start
        self.done: set[int] = set()
        self.episode_rewards: list[float] = []
        self.sunday = np.zeros(5, dtype=int)
        self.sunday_by_week = np.zeros((N_WEEKS, 5), dtype=int)
        self.first_episode_start: float | None = None
        self.lstm_zero_at_first_rollout: bool | None = None

    def _on_step(self) -> bool:
        if self.record_first_start and self.first_episode_start is None:
            flag = self.locals.get("episode_starts")
            self.first_episode_start = float(flag.reshape(-1)[0])
            payload = {
                "first_collected_episode_start": self.first_episode_start,
                "lstm_zero_at_first_rollout_start": self.lstm_zero_at_first_rollout,
            }
            _write_json(OUT / "continuation_first_step.json", payload)
            _log(f"CONTINUATION {json.dumps(payload)}")
            if self.first_episode_start != 1.0 or self.lstm_zero_at_first_rollout is not True:
                raise RuntimeError("fine-tuning did not start from a reset recurrent episode")
        for info in self.locals.get("infos") or []:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
            if int(info.get("phase", -1)) == 1 and info.get("last_action") is not None:
                action = int(info["last_action"])
                week_index = int(info.get("week_index", -1))
                if 0 <= action < 5 and 0 <= week_index < N_WEEKS:
                    self.sunday[action] += 1
                    self.sunday_by_week[week_index, action] += 1
        steps = int(self.num_timesteps)
        if steps % 10_000 < 128 and steps % 128 == 0:
            _log(
                f"PROGRESS stage={self.stage_name} steps={steps} "
                f"episodes={len(self.episode_rewards)} updates={int(self.model._n_updates)}"
            )
        return True

    def _on_rollout_start(self) -> None:
        if self.record_first_start and self.lstm_zero_at_first_rollout is None:
            self.lstm_zero_at_first_rollout = lstm_state_is_zero(self.model)
        steps = int(self.model.num_timesteps)
        due = due_milestones(steps, self._milestones, self.done)
        if not due:
            return
        self.done.update(due)
        after_update = steps > 0 and int(self.model._n_updates) > 0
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
    config_paths = {
        "dqn": DQN_DIR / "config.json",
        "dqn_curriculum": CURRICULUM_DQN_DIR / "config.json",
        "ppo": PPO_DIR / "config.json",
        "ppo_curriculum": CURRICULUM_PPO_DIR / "config.json",
        "ppo_recurrent": RECURRENT_DIR / "config.json",
    }
    if meta.get("dataset") != "validation_L2_4w" or int(meta.get("scenario_seed")) != 200_004:
        raise RuntimeError("threshold baseline is not validation_L2_4w seed 200004")
    for name, path in config_paths.items():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("dataset") != "validation_L2_4w" or int(config.get("scenario_seed")) != 200_004:
            raise RuntimeError(f"{name} baseline is not the same validation set")
    frames = {
        "threshold": pd.read_csv(BASELINE_DIR / "episodes.csv"),
        "hindsight_full_buy": pd.read_csv(BASELINE_DIR / "episodes.csv"),
        "dqn": pd.read_csv(DQN_DIR / "episodes_final.csv"),
        "dqn_curriculum": pd.read_csv(CURRICULUM_DQN_DIR / "episodes_final.csv"),
        "ppo": pd.read_csv(PPO_DIR / "episodes_final.csv"),
        "ppo_curriculum": pd.read_csv(CURRICULUM_PPO_DIR / "episodes_final.csv"),
        "ppo_recurrent": pd.read_csv(RECURRENT_DIR / "episodes_final.csv"),
    }
    direct = json.loads((RECURRENT_DIR / "training_diagnostics.json").read_text(encoding="utf-8"))
    current = final_episodes.sort_values("episode")
    comparison = {
        "scenario_compatible": True,
        "hindsight_role": "privileged reference, not a deployable trading policy",
        "one_seed_note": (
            "These gaps are one seed. They are not an isolated memory advantage "
            "and not a general curriculum advantage."
        ),
        "budget_note": (
            "Direct Recurrent PPO's collected steps are both agent decisions and "
            "environment steps. The selling-only stage counts 48 decisions per "
            "episode; the wrapper adds four Sunday purchases underneath them."
        ),
        "direct_recurrent_saved_budget": {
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
        "dqn_curriculum": "previously trained curriculum DQN",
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
        or env.obs_mode != "min"
        or tuple(env.observation_space.shape) != (18,)
        or int(env.action_space.n) != 5
        or env.risk_mode != "neutral"
        or env.auto_liquidate_last_slot
        or env._fixed_weeks is not None
    ):
        raise RuntimeError("L2 environment does not match the requested configuration")


def _assert_model(model: RecurrentPPO) -> None:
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
        raise RuntimeError("Recurrent PPO hyperparameters do not match the direct L2 run")


def _stage_diagnostics(name, model, trace, *, requested, started_steps, started_updates, inner_steps, train_seconds, eval_seconds, phase1_note) -> dict:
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
        "gradient_epochs": int(model._n_updates) - started_updates,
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
    global _LOG
    running = _other_training_processes()
    if running:
        raise RuntimeError(f"another training process is running: {running}")
    existing = [name for name in OUTPUTS if (OUT / name).exists()]
    if existing or (OUT / "checkpoints").exists():
        raise RuntimeError(f"refusing to overwrite existing outputs: {existing}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir()
    _LOG = LOG_PATH.open("w", encoding="utf-8")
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
    model = build_recurrent_ppo(seller_train, seed=SEED)
    _assert_model(model)
    _write_json(
        OUT / "config.json",
        {
            "algorithm": "ppo_recurrent_curriculum",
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
            "lstm_hidden_size": int(model.policy.lstm_actor.hidden_size),
            "n_lstm_layers": int(model.policy.lstm_actor.num_layers),
            "shared_lstm": bool(model.policy.shared_lstm),
            "enable_critic_lstm": bool(model.policy.enable_critic_lstm),
            "loaded_previous_weights": False,
            "dataset": eval_set.name,
            "scenario_seed": int(eval_set.seed),
            "n_validation_episodes": N_EPISODES,
        },
    )
    _log("CONFIG written")
    weeks = eval_set.episode(0)
    state_report = {
        "unrestricted": _verify_episode(
            model,
            full_eval,
            weeks,
            expected_decisions=52,
            boundaries=((13, 1, 0), (26, 2, 0), (39, 3, 0)),
        ),
        "selling_only": _verify_episode(
            model,
            seller_eval,
            weeks,
            expected_decisions=48,
            boundaries=((12, 1, 1), (24, 2, 1), (36, 3, 1)),
        ),
    }
    state_report["passed"] = bool(
        state_report["unrestricted"]["passed"] and state_report["selling_only"]["passed"]
    )
    _write_json(OUT / "recurrent_state_check.json", state_report)
    _log(f"RECURRENT_STATE passed={state_report['passed']}")
    if not state_report["passed"]:
        raise RuntimeError("recurrent state check failed before training")
    results: dict[tuple[str, int], dict] = {}

    def evaluate_seller(current, steps, *, after_update, milestones) -> None:
        results[("seller", steps)] = _evaluate_selling(
            current, seller_eval, eval_set, steps, after_update=after_update, milestones=milestones
        )

    seller_trace = _Trace((0, 50_000), evaluate_seller, stage_name="seller", record_first_start=False)
    seller_started = time.perf_counter()
    model.learn(total_timesteps=STAGE_STEPS, callback=seller_trace, progress_bar=False)
    seller_elapsed = time.perf_counter() - seller_started
    seller_counter.restore()
    seller_agent = int(model.num_timesteps)
    if seller_agent < STAGE_STEPS or seller_agent % 128 != 0:
        raise RuntimeError(f"unexpected seller steps {seller_agent}")
    save_recurrent_ppo(model, SELLER_PATH)
    _log(f"SELLER saved {SELLER_PATH}")
    seller_eval_during = sum(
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
        started_updates=0,
        inner_steps=seller_counter.n,
        train_seconds=seller_elapsed - seller_eval_during,
        eval_seconds=seller_eval_seconds,
        phase1_note=(
            "Phase-1 counts in selling-only training are automatic wrapper purchases "
            "seen when a Saturday step returns the next Monday. They are not agent Sunday choices."
        ),
    )
    _write_json(OUT / "stage1_diagnostics.json", stage1)

    full_raw = make_train_env("L2")
    _assert_l2(full_raw)
    full_counter = _StepCounter(full_raw)
    transferred = load_for_transfer(SELLER_PATH, full_raw)
    _assert_model(transferred)
    prepare_continuation(transferred)
    transferred.rollout_buffer.reset()
    weights_match = policy_matches(transferred, model)
    optim_match = optimizer_matches(transferred, model)
    transfer = {
        "weights_match": weights_match,
        "optimizer_match": optim_match,
        "num_timesteps": int(transferred.num_timesteps),
        "num_timesteps_match": int(transferred.num_timesteps) == seller_agent,
        "n_updates": int(transferred._n_updates),
        "n_updates_match": int(transferred._n_updates) == int(model._n_updates),
        "lstm_zero": lstm_state_is_zero(transferred),
        "episode_start": bool(np.asarray(transferred._last_episode_starts).reshape(-1)[0]),
        "last_obs_is_none": transferred._last_obs is None,
        "rollout_buffer_pos": int(transferred.rollout_buffer.pos),
        "rollout_buffer_full": bool(transferred.rollout_buffer.full),
        "note": (
            "prepare_continuation zeros both LSTM states, sets episode_start, and "
            "clears the carried observation. learn(reset_num_timesteps=False) then "
            "resets the environment because no observation is current."
        ),
    }
    _write_json(OUT / "transfer.json", transfer)
    _log(
        "TRANSFER "
        f"weights={weights_match} optim={optim_match} "
        f"steps={transfer['num_timesteps']} updates={transfer['n_updates']} "
        f"lstm_zero={transfer['lstm_zero']} episode_start={transfer['episode_start']} "
        f"buffer_pos={transfer['rollout_buffer_pos']}"
    )
    if not (
        weights_match
        and optim_match
        and transfer["num_timesteps_match"]
        and transfer["n_updates_match"]
        and transfer["lstm_zero"]
        and transfer["episode_start"] is True
        and transfer["last_obs_is_none"]
        and transfer["rollout_buffer_pos"] == 0
        and transfer["rollout_buffer_full"] is False
    ):
        raise RuntimeError("transfer did not keep the networks and a reset recurrent state")

    before_updates = int(transferred._n_updates)
    results[("full", seller_agent)] = _evaluate_full(
        transferred,
        full_eval,
        eval_set,
        seller_agent,
        after_update=True,
        milestones=[STAGE_STEPS],
        stage="full_before_finetune",
    )

    def evaluate_full(current, steps, *, after_update, milestones) -> None:
        results[("full", steps)] = _evaluate_full(
            current,
            full_eval,
            eval_set,
            steps,
            after_update=after_update,
            milestones=milestones,
            stage="full",
        )

    finetune_trace = _Trace(
        (seller_agent + 50_000,),
        evaluate_full,
        stage_name="full",
        record_first_start=True,
    )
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
    additional = final_steps - seller_agent
    if additional < STAGE_STEPS or additional % 128 != 0:
        raise RuntimeError(f"unexpected fine-tuning steps {additional}")
    save_recurrent_ppo(transferred, FINAL_PATH)
    _log(f"FINAL saved {FINAL_PATH}")
    full_eval_during = sum(item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full")
    evaluate_full(transferred, final_steps, after_update=True, milestones=[seller_agent + STAGE_STEPS])
    final = results[("full", final_steps)]

    loaded = load_recurrent_ppo(FINAL_PATH)
    loaded_actions: list[int] = []
    for episode_weeks in eval_set.episodes():
        obs, info = full_eval.reset(options={"weeks": episode_weeks})
        policy = RecurrentPPOPolicy(loaded)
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

    full_eval_seconds = sum(item["payload"]["eval_seconds"] for key, item in results.items() if key[0] == "full")
    pre_finetune_eval = results[("full", seller_agent)]["payload"]["eval_seconds"]
    in_loop = full_eval_during - pre_finetune_eval
    stage2 = _stage_diagnostics(
        "unrestricted_finetune",
        transferred,
        finetune_trace,
        requested=STAGE_STEPS,
        started_steps=seller_agent,
        started_updates=before_updates,
        inner_steps=full_counter.n,
        train_seconds=finetune_elapsed - in_loop,
        eval_seconds=full_eval_seconds - pre_finetune_eval,
        phase1_note=(
            "These are Sunday actions sampled by the unrestricted policy during fine-tuning."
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
    _write_json(OUT / "training_diagnostics.json", {"stage1": stage1, "stage2": stage2, "budgets": budgets})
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
            "sb3_contrib": version("sb3-contrib"),
        },
        "test_split_accessed": False,
        "rl_models_loaded_before_training": False,
    }
    _write_json(OUT / "runtime.json", runtime)
    _log(
        f"TRAIN_DONE seller_steps={seller_agent} seller_env_steps={seller_counter.n} "
        f"full_additional={additional} full_env_steps={full_counter.n} "
        f"updates={budgets['total_gradient_epochs']} "
        f"buy_freq={final['payload']['metrics']['mean_purchase_frequency']}"
    )
    for name, item in comparison["policies"].items():
        _log(f"COMPARE {name} gap={item['curriculum_minus_baseline_mean_terminal_wealth']:.2f}")
    _LOG.close()


if __name__ == "__main__":
    main()
