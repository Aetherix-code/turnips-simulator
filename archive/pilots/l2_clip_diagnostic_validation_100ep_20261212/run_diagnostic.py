"""Clipping diagnostic for the existing L2 observation bounds. Evaluation only.

Threshold and the privileged full-buy hindsight seller are run on the first 100
four-week validation episodes. No RL model is loaded and the test split is not
built. Clipping limits are read and not changed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.config import env_config_for
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.obs import feature_blocks, obs_layout

OUT = Path(__file__).resolve().parent
N_EPISODES = 100
VALIDATION_SEED = 200_004
N_WEEKS = 4
DECISIONS_PER_WEEK = 13


def _limits() -> tuple[float, float]:
    blocks = {block.name: block for block in feature_blocks("min", "L2")}
    hist_blocks = {block.name: block for block in feature_blocks("hist", "L2")}
    if blocks["wealth_scaled"].high != hist_blocks["wealth_scaled"].high:
        raise RuntimeError("min and hist cash limits differ")
    if blocks["inventory_ratio"].high != hist_blocks["inventory_ratio"].high:
        raise RuntimeError("min and hist inventory limits differ")
    return float(blocks["wealth_scaled"].high), float(blocks["inventory_ratio"].high)


def _make_env(obs_mode: str) -> TurnipEnv:
    config = env_config_for("L2_4")
    return TurnipEnv(
        level=config.level,
        n_weeks=config.n_weeks,
        B0=config.B0,
        weekly_income=config.weekly_income,
        obs_mode=obs_mode,
        risk_mode=config.risk_mode,
        auto_liquidate_last_slot=config.auto_liquidate_last_slot,
        reward_scale=config.reward_scale,
    )


def _shared_equal(obs_min: np.ndarray, obs_hist: np.ndarray) -> bool:
    min_layout = obs_layout("min", "L2")
    hist_layout = obs_layout("hist", "L2")
    names = (
        "phase_onehot",
        "price_ratio",
        "base_scaled",
        "inventory_ratio",
        "wealth_scaled",
        "week_fraction",
    )
    return all(
        np.array_equal(obs_min[min_layout[name]], obs_hist[hist_layout[name]]) for name in names
    )


def _evaluate(policy_name: str, factory, episodes, cash_limit: float, inventory_limit: float) -> dict:
    env_min = _make_env("min")
    env_hist = _make_env("hist")
    budget = float(env_min.B0)
    rows = []
    wealth_rows = []
    shared_mismatches = 0
    started = time.perf_counter()
    for episode, weeks in enumerate(episodes):
        policy = factory()
        obs_min, info_min = env_min.reset(options={"weeks": weeks})
        obs_hist, info_hist = env_hist.reset(options={"weeks": weeks})
        policy.reset(info_min)
        max_cash = 0
        max_inventory_value = 0
        cash_clips = 0
        inventory_clips = 0
        terminated = False
        while not terminated:
            state = info_min["state"]
            bells = int(state["bells"])
            held = int(state["held"])
            base = int(state["base"])
            week = int(state["week_index"])
            cash_ratio = bells / budget
            inventory_value = held * base
            inventory_ratio = inventory_value / budget
            cash_clipped = cash_ratio > cash_limit
            inventory_clipped = inventory_ratio > inventory_limit
            if not _shared_equal(obs_min, obs_hist):
                shared_mismatches += 1
            rows.append(
                {
                    "episode": episode,
                    "week_index": week,
                    "cash_clipped": cash_clipped,
                    "inventory_clipped": inventory_clipped,
                }
            )
            max_cash = max(max_cash, bells)
            max_inventory_value = max(max_inventory_value, inventory_value)
            cash_clips += int(cash_clipped)
            inventory_clips += int(inventory_clipped)
            action = int(policy.act(obs_min, info_min))
            obs_min, _reward, terminated, truncated, info_min = env_min.step(action)
            obs_hist, _reward_h, terminated_h, truncated_h, info_hist = env_hist.step(action)
            if truncated or truncated_h or terminated != terminated_h:
                raise RuntimeError(f"episode {episode} diverged between min and hist")
            if terminated:
                break
        summary = env_min.episode_summary()
        wealth_rows.append(
            {
                "policy": policy_name,
                "episode": episode,
                "terminal_wealth": int(summary["final_wealth"]),
                "trading_profit": int(summary["total_profit"]),
                "income_total": int(summary["income_total"]),
                "max_cash": int(max_cash),
                "max_inventory_value": int(max_inventory_value),
                "cash_clipped_states": int(cash_clips),
                "inventory_clipped_states": int(inventory_clips),
            }
        )
    elapsed = time.perf_counter() - started
    frame = pd.DataFrame(rows)
    wealth = pd.DataFrame(wealth_rows)
    n_states = int(len(frame))
    cash_n = int(frame["cash_clipped"].sum())
    inventory_n = int(frame["inventory_clipped"].sum())
    either = frame["cash_clipped"] | frame["inventory_clipped"]
    episodes_clipped = int(either.groupby(frame["episode"]).any().sum())
    by_week = []
    for week, group in frame.groupby("week_index", sort=True):
        week_n = int(len(group))
        week_cash = int(group["cash_clipped"].sum())
        week_inventory = int(group["inventory_clipped"].sum())
        by_week.append(
            {
                "policy": policy_name,
                "week_index": int(week),
                "n_states": week_n,
                "cash_clipped_states": week_cash,
                "cash_clipped_percent": 100.0 * week_cash / week_n,
                "inventory_clipped_states": week_inventory,
                "inventory_clipped_percent": 100.0 * week_inventory / week_n,
            }
        )
    terminal = wealth["terminal_wealth"].to_numpy(dtype=np.float64)
    return {
        "policy": policy_name,
        "n_states": n_states,
        "max_cash": int(wealth["max_cash"].max()),
        "max_inventory_value": int(wealth["max_inventory_value"].max()),
        "max_terminal_wealth": int(terminal.max()),
        "cash_clipped_states": cash_n,
        "cash_clipped_percent": 100.0 * cash_n / n_states,
        "inventory_clipped_states": inventory_n,
        "inventory_clipped_percent": 100.0 * inventory_n / n_states,
        "episodes_with_any_clipped_state": episodes_clipped,
        "episodes_with_any_clipped_state_percent": 100.0 * episodes_clipped / N_EPISODES,
        "shared_feature_mismatches": shared_mismatches,
        "terminal_wealth_median": float(np.median(terminal)),
        "terminal_wealth_p90": float(np.quantile(terminal, 0.90)),
        "terminal_wealth_p95": float(np.quantile(terminal, 0.95)),
        "terminal_wealth_max": float(terminal.max()),
        "runtime_seconds": elapsed,
        "by_week": by_week,
        "episodes": wealth,
    }


def main() -> None:
    started = time.perf_counter()
    cash_limit, inventory_limit = _limits()
    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    if eval_set.n_episodes != N_EPISODES or eval_set.n_weeks != N_WEEKS:
        raise RuntimeError("refusing to score a set other than 100 four-week episodes")
    episodes = list(eval_set.episodes())
    policies = [
        ("threshold", lambda: ThresholdPolicy(theta=2.0)),
        ("hindsight_full_buy", HindsightPolicy),
    ]
    results = [
        _evaluate(name, factory, episodes, cash_limit, inventory_limit) for name, factory in policies
    ]
    episode_frame = pd.concat([result["episodes"] for result in results], ignore_index=True)
    week_frame = pd.DataFrame([row for result in results for row in result["by_week"]])
    episode_frame.to_csv(OUT / "episode_wealth.csv", index=False)
    week_frame.to_csv(OUT / "clipping_by_week.csv", index=False)
    summary_rows = []
    for result in results:
        summary_rows.append({key: value for key, value in result.items() if key not in {"by_week", "episodes"}})
    pd.DataFrame(summary_rows).to_csv(OUT / "summary.csv", index=False)
    payload = {
        "dataset": eval_set.name,
        "split": "validation",
        "scenario_seed": int(eval_set.seed),
        "n_episodes": N_EPISODES,
        "n_weeks": N_WEEKS,
        "level": "L2",
        "B0": 100_000,
        "weekly_income": 5_000,
        "risk_mode": "neutral",
        "auto_liquidate_last_slot": False,
        "cash_clip_limit_over_B0": cash_limit,
        "inventory_clip_limit_over_B0": inventory_limit,
        "inventory_value_definition": "held * current week base, the purchase cost of the inventory",
        "decision_states": "52 public states per episode, excluding the post-termination observation",
        "percentile_method": "numpy linear quantile",
        "policies": [
            {"name": "threshold", "theta": 2.0, "role": "playable"},
            {
                "name": "hindsight_full_buy",
                "role": "privileged_diagnostic_reference",
                "deployable": False,
                "note": "Buys the full Sunday quantity and sells at the best future price of the current week.",
            },
        ],
        "summaries": summary_rows,
        "clipping_by_week": week_frame.to_dict(orient="records"),
        "total_runtime_seconds": time.perf_counter() - started,
        "learn_called": False,
        "rl_models_loaded": False,
        "test_split_accessed": False,
        "bounds_changed": False,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for row in summary_rows:
        print(
            f"{row['policy']} states={row['n_states']} max_cash={row['max_cash']} "
            f"max_inventory={row['max_inventory_value']} max_terminal={row['max_terminal_wealth']} "
            f"cash_clip={row['cash_clipped_states']} ({row['cash_clipped_percent']:.2f}%) "
            f"inventory_clip={row['inventory_clipped_states']} ({row['inventory_clipped_percent']:.2f}%) "
            f"episodes={row['episodes_with_any_clipped_state']} "
            f"shared_mismatches={row['shared_feature_mismatches']} "
            f"seconds={row['runtime_seconds']:.3f}",
            flush=True,
        )
    print(f"total_seconds={payload['total_runtime_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
