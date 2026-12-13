"""Train PPO on the selling-only diagnostic. The original training path is unchanged.

Each counted step is one selling decision. A completed episode contains 12
decisions, not 13. Sunday is purchased by the wrapper, not by the agent.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from turnip.agents.ppo import (
    CheckpointEvalCallback,
    PPOPolicy,
    _format_float,
    _logged_train_metrics,
    build_ppo,
    deterministic_actions,
    make_train_env,
)
from turnip.baselines.threshold import ThresholdPolicy
from turnip.eval_sets import build_split_set
from turnip.metrics import summarize_weeks
from turnip.rollout import RECORD_FIELDS
from turnip.selling_only import SellingOnlyEnv

SELL_MODEL_PATH = Path("results/models/ppo_l1_sellonly_100k")
UNRESTRICTED_PATH = Path("results/models/ppo_l1_min_100k")
CHECKPOINTS = (10_000, 25_000, 50_000, 75_000, 100_000)


def make_selling_env() -> SellingOnlyEnv:
    """The same L1 environment as the unrestricted runs, with Sunday bought automatically."""
    return SellingOnlyEnv(make_train_env())


def rollout(env, factory, eval_set, policy_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Replay ``eval_set`` and return the week table plus one action row per episode."""
    rows: list[dict] = []
    chosen: list[list[int]] = []
    for index, weeks in enumerate(eval_set.episodes()):
        obs, info = env.reset(options={"weeks": weeks})
        policy = factory()
        policy.reset(info)
        actions: list[int] = []
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            actions.append(action)
            obs, _reward, terminated, truncated, info = env.step(action)
        chosen.append(actions)
        for record in env.week_log:
            row = {"policy": policy_name, "episode": index}
            row.update({field: record[field] for field in RECORD_FIELDS})
            rows.append(row)
    return pd.DataFrame(rows), np.asarray(chosen, dtype=int)


def _sell_actions(actions: np.ndarray) -> np.ndarray:
    """Drop Sunday when the row is an unrestricted 13-step episode."""
    if actions.shape[1] == 13:
        return actions[:, 1:]
    return actions


def _counts_line(actions: np.ndarray) -> str:
    totals = np.bincount(actions.reshape(-1), minlength=5)
    return ",".join(str(int(count)) for count in totals)


def _histogram_line(counts: np.ndarray) -> str:
    return ",".join(str(int(count)) for count in counts.sum(axis=0))


def _phase_line(actions: np.ndarray) -> str:
    """``slot:modal_action/mean_fraction`` for each selling slot."""
    parts: list[str] = []
    for slot in range(actions.shape[1]):
        column = actions[:, slot]
        modal = int(np.bincount(column, minlength=5).argmax())
        parts.append(f"{slot}:{modal}/{float(column.mean()) / 4.0:.2f}")
    return " ".join(parts)


def _phase_line_from_counts(counts: np.ndarray) -> str:
    parts: list[str] = []
    for slot in range(counts.shape[0]):
        total = int(counts[slot].sum())
        if total == 0:
            parts.append(f"{slot}:na")
            continue
        modal = int(counts[slot].argmax())
        fraction = float(np.dot(counts[slot], np.arange(5)) / total / 4.0)
        parts.append(f"{slot}:{modal}/{fraction:.2f}")
    return " ".join(parts)


def report_policy(
    name: str,
    frame: pd.DataFrame,
    actions: np.ndarray,
    *,
    actual_steps: int | None,
    target: str,
    episode_rewards: Sequence[float],
    train_counts: np.ndarray | None,
    train_seconds: float | None,
    metrics: dict[str, float] | None,
) -> None:
    """Print one deterministic evaluation, optionally with the training interval."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        summary = summarize_weeks(frame, n_boot=200)
    sold = float(frame["sold"].to_numpy(dtype=np.float64).mean())
    spoiled = float(frame["spoiled"].to_numpy(dtype=np.float64).mean())
    selling = _sell_actions(actions)
    sunday = ""
    if actions.shape[1] == 13:
        sunday = " sunday=" + _counts_line(actions[:, 0])
    recent = episode_rewards[-100:]
    mean_all = float(np.mean(episode_rewards)) if episode_rewards else float("nan")
    mean_recent = float(np.mean(recent)) if recent else float("nan")
    print(
        f"CHECKPOINT name={name} actual={actual_steps if actual_steps is not None else 'na'} "
        f"target={target} eval_episodes={int(summary['n_weeks'])} "
        f"decisions_per_episode={actions.shape[1]}"
        f"{'' if train_seconds is None else f' train_seconds={train_seconds:.2f}'}"
    )
    print(
        "  det_profit={profit} det_ratio={ratio} det_losing={losing} det_cvar={cvar} "
        "mean_sold={sold} mean_spoiled={spoiled}{sunday}".format(
            profit=_format_float(summary["mean_profit_bells"], 1),
            ratio=_format_float(summary["mean_profit_ratio"]),
            losing=_format_float(summary["losing_share"], 3),
            cvar=_format_float(summary["cvar5_bells"], 1),
            sold=_format_float(sold, 1),
            spoiled=_format_float(spoiled, 1),
            sunday=sunday,
        )
    )
    print(f"  sell_actions={_counts_line(selling)}")
    print(f"  sell_by_phase={_phase_line(selling)}")
    if episode_rewards or train_counts is not None:
        train_actions = "na" if train_counts is None else _histogram_line(train_counts)
        train_phases = "na" if train_counts is None else _phase_line_from_counts(train_counts)
        print(
            f"  train_episodes={len(episode_rewards)} ep_rew_all={_format_float(mean_all)} "
            f"ep_rew_last100={_format_float(mean_recent)} train_sell_actions={train_actions}"
        )
        print(f"  train_sell_by_phase={train_phases}")
    if metrics:
        print(
            "  ppo_loss={loss} pg_loss={pg} value_loss={value} entropy_loss={entropy} "
            "approx_kl={kl} clip_fraction={clip} explained_variance={explained} "
            "n_updates={updates}".format(
                loss=_format_float(metrics.get("train/loss", float("nan")), 6),
                pg=_format_float(metrics.get("train/policy_gradient_loss", float("nan")), 6),
                value=_format_float(metrics.get("train/value_loss", float("nan")), 6),
                entropy=_format_float(metrics.get("train/entropy_loss", float("nan")), 6),
                kl=_format_float(metrics.get("train/approx_kl", float("nan")), 6),
                clip=_format_float(metrics.get("train/clip_fraction", float("nan")), 6),
                explained=_format_float(metrics.get("train/explained_variance", float("nan")), 6),
                updates=_format_float(metrics.get("train/n_updates", float("nan")), 0),
            )
        )


class SellActionRecorder(BaseCallback):
    """Count stochastic selling actions by slot during training rollouts."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.counts = np.zeros((12, 5), dtype=int)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            action = info.get("last_action")
            if action is None:
                continue
            slot = int(info.get("phase", -1)) - 2
            action_index = int(action)
            if 0 <= slot < 12 and 0 <= action_index < 5:
                self.counts[slot, action_index] += 1
        return True

    def consume(self) -> np.ndarray:
        snapshot = self.counts.copy()
        self.counts[:] = 0
        return snapshot


def main() -> int:
    """Train the diagnostic seller and compare it on the fixed 500 validation weeks."""
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=500)
    sell_env = make_selling_env()
    full_env = make_train_env()
    train_env = make_selling_env()
    model = build_ppo(train_env, seed=42, ent_coef=0.0)

    print(eval_set.describe())
    print(
        "selling-only diagnostic: Sunday buy is forced, agent sells for 12 steps. "
        f"lr={model.learning_rate} gamma={model.gamma} gae_lambda={model.gae_lambda} "
        f"n_steps={model.n_steps} batch_size={model.batch_size} n_epochs={model.n_epochs} "
        f"net_arch={model.policy_kwargs.get('net_arch')} ent_coef={model.ent_coef} "
        f"n_envs={model.env.num_envs} seed=42 device={model.device}"
    )
    print("restricted decision problem: not equivalent to unrestricted PPO")

    threshold_frame, threshold_actions = rollout(
        full_env, lambda: ThresholdPolicy(theta=2.0), eval_set, "threshold_2.00"
    )
    report_policy(
        "threshold_2.00",
        threshold_frame,
        threshold_actions,
        actual_steps=None,
        target="na",
        episode_rewards=(),
        train_counts=None,
        train_seconds=None,
        metrics=None,
    )
    unrestricted = PPO.load(UNRESTRICTED_PATH, device="cpu")
    unrestricted_frame, unrestricted_actions = rollout(
        full_env, lambda: PPOPolicy(unrestricted), eval_set, "ppo_unrestricted_100k"
    )
    report_policy(
        "ppo_unrestricted_ent0_100096",
        unrestricted_frame,
        unrestricted_actions,
        actual_steps=100_096,
        target="100000",
        episode_rewards=(),
        train_counts=None,
        train_seconds=None,
        metrics=None,
    )

    def evaluate_seller(steps, targets, rewards, _interval, elapsed, recorder):
        frame, actions = rollout(sell_env, lambda: PPOPolicy(model), eval_set, "ppo_sell")
        report_policy(
            "ppo_sell",
            frame,
            actions,
            actual_steps=steps,
            target=",".join(str(target) for target in targets),
            episode_rewards=rewards,
            train_counts=recorder.consume(),
            train_seconds=elapsed,
            metrics=_logged_train_metrics(model),
        )

    report_policy(
        "ppo_sell",
        *rollout(sell_env, lambda: PPOPolicy(model), eval_set, "ppo_sell_untrained"),
        actual_steps=0,
        target="0",
        episode_rewards=(),
        train_counts=np.zeros((12, 5), dtype=int),
        train_seconds=0.0,
        metrics=None,
    )

    recorder = SellActionRecorder()
    started = time.perf_counter()
    callback = CheckpointEvalCallback(
        CHECKPOINTS,
        lambda steps, due, rewards, interval, elapsed: evaluate_seller(
            steps, due, rewards, interval, elapsed, recorder
        ),
        started=started,
    )
    model.learn(
        total_timesteps=100_000,
        callback=CallbackList([recorder, callback]),
        progress_bar=False,
    )
    wall = time.perf_counter() - started
    actual = int(model.num_timesteps)
    train_seconds = wall - callback.eval_seconds
    print(f"requested_timesteps {100_000}")
    print(f"actual_selling_steps {actual}")
    print(f"completed_training_episodes {len(callback.episode_rewards)}")
    lengths = [int(info["l"]) for info in (model.ep_info_buffer or [])]
    if lengths:
        print(f"recent_episode_length_mean {float(np.mean(lengths)):.2f}")
    print(f"train_seconds {train_seconds:.2f}")
    print(f"eval_seconds {callback.eval_seconds:.2f}")
    print(f"wall_seconds {wall:.2f}")
    print(f"steps_per_second {actual / train_seconds if train_seconds else float('nan'):.1f}")

    SELL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(SELL_MODEL_PATH)
    loaded = PPO.load(SELL_MODEL_PATH, device="cpu")
    obs, _info = sell_env.reset(seed=0)
    original = deterministic_actions(model, [obs])
    restored = deterministic_actions(loaded, [obs])
    same = original == restored
    print(f"save_load_match {same} path {SELL_MODEL_PATH}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
