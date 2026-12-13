"""Repeat the L2 clipping diagnostic after logarithmic resource normalization.

Compares Threshold and the privileged hindsight seller with the diagnostic saved
before the normalization change. Does not train, load an RL model, or read the
test split.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.config import env_config_for
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.obs import _L2_LOG_RESOURCE_HIGH, _L2_MAX_RESOURCE_RATIO, feature_blocks, obs_layout

OUT = Path(__file__).resolve().parent
PREVIOUS = (
    Path(__file__).resolve().parents[1]
    / "l2_clip_diagnostic_validation_100ep_20261212"
    / "episode_wealth.csv"
)
N_EPISODES = 100
VALIDATION_SEED = 200_004
N_WEEKS = 4
OLD_CAP = 20.0
B0 = 100_000.0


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


def _within_bounds(obs: np.ndarray, low: np.ndarray, high: np.ndarray) -> bool:
    return bool(np.all(obs >= low) and np.all(obs <= high))


def _evaluate(name: str, factory, episodes) -> dict:
    env_min = _make_env("min")
    env_hist = _make_env("hist")
    low, high = env_min.observation_space.low, env_min.observation_space.high
    min_layout = obs_layout("min", "L2")
    hist_layout = obs_layout("hist", "L2")
    budget = float(env_min.B0)
    wealth_rows = []
    old_cash_values: list[tuple[int, float]] = []
    old_inventory_values: list[tuple[int, float]] = []
    bound_violations = 0
    clip_activations = 0
    shared_mismatches = 0
    old_cash_states = 0
    old_inventory_states = 0
    started = time.perf_counter()
    for episode, weeks in enumerate(episodes):
        policy = factory()
        obs_min, info = env_min.reset(options={"weeks": weeks})
        obs_hist, info_hist = env_hist.reset(options={"weeks": weeks})
        policy.reset(info)
        max_cash = 0
        max_inventory_value = 0
        terminated = False
        while not terminated:
            state = info["state"]
            bells = int(state["bells"])
            held = int(state["held"])
            base = int(state["base"])
            cash_ratio = bells / budget
            inventory_value = held * base
            inventory_ratio = inventory_value / budget
            if not _within_bounds(obs_min, low, high) or not _within_bounds(
                obs_hist, env_hist.observation_space.low, env_hist.observation_space.high
            ):
                bound_violations += 1
            observed_cash = float(obs_min[min_layout["wealth_scaled"]][0])
            observed_inventory = float(obs_min[min_layout["inventory_ratio"]][0])
            expected_cash = float(np.float32(math.log1p(cash_ratio)))
            expected_inventory = float(np.float32(math.log1p(inventory_ratio)))
            if observed_cash != expected_cash or observed_inventory != expected_inventory:
                clip_activations += 1
            if obs_min[min_layout["wealth_scaled"]] != obs_hist[hist_layout["wealth_scaled"]]:
                shared_mismatches += 1
            if obs_min[min_layout["inventory_ratio"]] != obs_hist[hist_layout["inventory_ratio"]]:
                shared_mismatches += 1
            if cash_ratio > OLD_CAP:
                old_cash_states += 1
                old_cash_values.append((bells, observed_cash))
            if inventory_ratio > OLD_CAP:
                old_inventory_states += 1
                old_inventory_values.append((inventory_value, observed_inventory))
            max_cash = max(max_cash, bells)
            max_inventory_value = max(max_inventory_value, inventory_value)
            action = int(policy.act(obs_min, info))
            obs_min, _reward, terminated, truncated, info = env_min.step(action)
            obs_hist, _reward_h, terminated_h, truncated_h, info_hist = env_hist.step(action)
            if truncated or truncated_h or terminated != terminated_h:
                raise RuntimeError(f"{name} episode {episode} diverged")
            if int(info["state"]["bells"]) != int(info_hist["state"]["bells"]):
                raise RuntimeError(f"{name} episode {episode} cash diverged")
        summary = env_min.episode_summary()
        wealth_rows.append(
            {
                "policy": name,
                "episode": episode,
                "terminal_wealth": int(summary["final_wealth"]),
                "trading_profit": int(summary["total_profit"]),
                "income_total": int(summary["income_total"]),
                "max_cash": int(max_cash),
                "max_inventory_value": int(max_inventory_value),
            }
        )
    cash_raw = {raw for raw, _obs in old_cash_values}
    cash_pairs = {(raw, obs) for raw, obs in old_cash_values}
    inventory_raw = {raw for raw, _obs in old_inventory_values}
    inventory_pairs = {(raw, obs) for raw, obs in old_inventory_values}
    return {
        "policy": name,
        "runtime_seconds": time.perf_counter() - started,
        "episodes": pd.DataFrame(wealth_rows),
        "old_cash_states": old_cash_states,
        "old_inventory_states": old_inventory_states,
        "old_cash_distinguishable": len(cash_raw) == len({obs for _raw, obs in cash_pairs})
        and len(cash_raw) == len({raw for raw, _obs in cash_pairs}),
        "old_inventory_distinguishable": len(inventory_raw) == len({obs for _raw, obs in inventory_pairs}),
        "bound_violations": bound_violations,
        "clip_activations": clip_activations,
        "shared_mismatches": shared_mismatches,
        "max_terminal_wealth": int(max(row["terminal_wealth"] for row in wealth_rows)),
        "max_cash": int(max(row["max_cash"] for row in wealth_rows)),
        "max_inventory_value": int(max(row["max_inventory_value"] for row in wealth_rows)),
    }


def main() -> None:
    started = time.perf_counter()
    if not PREVIOUS.is_file():
        raise RuntimeError(f"missing previous diagnostic: {PREVIOUS}")
    previous = pd.read_csv(PREVIOUS)
    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    episodes = list(eval_set.episodes())
    results = [
        _evaluate("threshold", lambda: ThresholdPolicy(theta=2.0), episodes),
        _evaluate("hindsight_full_buy", HindsightPolicy, episodes),
    ]
    frames = []
    comparisons = []
    for result in results:
        current = result["episodes"]
        frames.append(current)
        prior = previous[previous["policy"] == result["policy"]].sort_values("episode")
        merged = current.merge(prior, on=["policy", "episode"], suffixes=("", "_previous"))
        wealth_match = bool(np.array_equal(merged["terminal_wealth"], merged["terminal_wealth_previous"]))
        cash_match = bool(np.array_equal(merged["max_cash"], merged["max_cash_previous"]))
        inventory_match = bool(
            np.array_equal(merged["max_inventory_value"], merged["max_inventory_value_previous"])
        )
        profit_match = bool(np.array_equal(merged["trading_profit"], merged["trading_profit_previous"]))
        comparisons.append(
            {
                "policy": result["policy"],
                "terminal_wealth_unchanged": wealth_match,
                "max_cash_unchanged": cash_match,
                "max_inventory_value_unchanged": inventory_match,
                "trading_profit_unchanged": profit_match,
                "old_cash_states": result["old_cash_states"],
                "old_inventory_states": result["old_inventory_states"],
                "old_cash_distinguishable": result["old_cash_distinguishable"],
                "old_inventory_distinguishable": result["old_inventory_distinguishable"],
                "bound_violations": result["bound_violations"],
                "clip_activations": result["clip_activations"],
                "shared_mismatches": result["shared_mismatches"],
                "max_terminal_wealth": result["max_terminal_wealth"],
                "max_cash": result["max_cash"],
                "max_inventory_value": result["max_inventory_value"],
                "runtime_seconds": result["runtime_seconds"],
            }
        )
        print(
            f"{result['policy']} wealth_match={wealth_match} cash_match={cash_match} "
            f"inventory_match={inventory_match} profit_match={profit_match} "
            f"old_cash={result['old_cash_states']} old_inventory={result['old_inventory_states']} "
            f"distinguishable={result['old_cash_distinguishable']},{result['old_inventory_distinguishable']} "
            f"violations={result['bound_violations']} clips={result['clip_activations']} "
            f"seconds={result['runtime_seconds']:.3f}",
            flush=True,
        )
    pd.concat(frames, ignore_index=True).to_csv(OUT / "episode_wealth.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "comparison.csv", index=False)
    examples = {
        "zero": 0.0,
        "one_budget": float(np.float32(math.log1p(1.0))),
        "old_cap_2000000_bells": float(np.float32(math.log1p(2_000_000 / B0))),
        "threshold_max_4758179_bells": float(np.float32(math.log1p(4_758_179 / B0))),
        "hindsight_max_10566055_bells": float(np.float32(math.log1p(10_566_055 / B0))),
    }
    payload = {
        "dataset": eval_set.name,
        "scenario_seed": int(eval_set.seed),
        "n_episodes": N_EPISODES,
        "n_weeks": N_WEEKS,
        "previous_diagnostic": str(PREVIOUS),
        "normalization": "log1p(bells / B0) and log1p(held * base / B0) on L2 only",
        "max_resource_ratio": _L2_MAX_RESOURCE_RATIO,
        "log_resource_high": _L2_LOG_RESOURCE_HIGH,
        "feature_highs": {
            block.name: block.high
            for block in feature_blocks("min", "L2")
            if block.name in {"wealth_scaled", "inventory_ratio"}
        },
        "examples_float32": examples,
        "policies": [
            {"name": "threshold", "theta": 2.0, "role": "playable"},
            {
                "name": "hindsight_full_buy",
                "role": "privileged_diagnostic_reference",
                "deployable": False,
            },
        ],
        "comparisons": comparisons,
        "total_runtime_seconds": time.perf_counter() - started,
        "rl_models_loaded": False,
        "test_split_accessed": False,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"total_seconds={payload['total_runtime_seconds']:.3f}", flush=True)
    print(
        f"bound ratio={_L2_MAX_RESOURCE_RATIO:.6f} log_high={_L2_LOG_RESOURCE_HIGH:.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
