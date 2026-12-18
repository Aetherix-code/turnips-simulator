"""Shared evaluation code for RL policies and reference baselines.

The public helpers here are used by the tuning search, the training-time
learning-curve callback, the ad-hoc CLI, and the final full-size evaluation.
All of them use the same :func:`turnip.rollout.run_policy` path so that the
environment, policy interface, and metrics are identical for every agent.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turnip.agents.dqn import DQNPolicy
from turnip.agents.ppo import PPOPolicy
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
)
from turnip.baselines.fixed_slot import FixedSlotPolicy
from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.random_policy import RandomPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.bayes.policy import BayesianPolicy, BayesianPolicyStats
from turnip.bayes.provider import BeliefObservationProvider
from turnip.env import BeliefProvider, TurnipEnv
from turnip.eval_sets import EvalSet, build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.rollout import run_policy

REPO = Path(__file__).resolve().parents[1]
KAPPA_SUMMARY = REPO / "results" / "bayes_kappa" / "summary.json"

# Keys are the report's level names. Values are (env level, weeks per episode).
LEVELS: dict[str, tuple[str, int]] = {
    "L0": ("L0", 1),
    "L1": ("L1", 1),
    "L2_4": ("L2", 4),
    "L2_12": ("L2", 12),
}

ALGORITHMS: tuple[str, ...] = ("dqn", "ppo", "ppo_recurrent")

DEFAULT_BELIEF_SETTINGS: dict[str, Any] = {
    "n_trajectories": 32,
    "seed": 0,
    "propagate_across_weeks": True,
}


def level_shape(level_key: str) -> tuple[str, int]:
    """Return ``(env_level, n_weeks)`` for a report-level key."""
    if level_key not in LEVELS:
        raise KeyError(f"level must be one of {sorted(LEVELS)}, got {level_key!r}")
    return LEVELS[level_key]


def default_obs_mode(level_key: str, algorithm: str) -> str:
    """The observation used by the main (non-ablation) runs."""
    if level_key == "L0":
        return "pattern_known"
    if algorithm == "dqn":
        return "hist"
    return "min"


def bayesian_kappa(level_key: str) -> float:
    """Best validation kappa for this level, or the historical 0.9 fallback."""
    if KAPPA_SUMMARY.exists():
        payload = json.loads(KAPPA_SUMMARY.read_text(encoding="utf-8"))
        levels = payload.get("levels", {})
        entry = levels.get(level_key)
        if isinstance(entry, dict) and entry.get("best_kappa") is not None:
            return float(entry["best_kappa"])
    return 0.9


def make_env(
    level_key: str,
    algorithm: str,
    *,
    obs_mode: str | None = None,
    seed: int | None = None,
    belief_settings: Mapping[str, Any] | None = None,
) -> TurnipEnv:
    """Build the environment for a report level and algorithm.

    ``algorithm`` only selects the environment module (DQN's history default
    versus PPO's minimum default); the actual observation is passed explicitly
    through ``obs_mode`` when needed.
    """
    from turnip.agents.dqn import make_train_env as make_dqn_env
    from turnip.agents.ppo import make_train_env as make_ppo_env

    env_level, _n_weeks = level_shape(level_key)
    mode = default_obs_mode(level_key, algorithm) if obs_mode is None else obs_mode
    provider: BeliefProvider | None = None
    if mode == "belief":
        settings = {**DEFAULT_BELIEF_SETTINGS, **(belief_settings or {})}
        provider = BeliefObservationProvider(
            n_trajectories=int(settings["n_trajectories"]),
            seed=int(settings["seed"]),
            propagate_across_weeks=bool(settings["propagate_across_weeks"]),
        )
    factory = make_dqn_env if algorithm == "dqn" else make_ppo_env
    # The public env key is the report key (L0, L1, L2_4, L2_12), not the
    # Gymnasium level string. Both modules accept those keys.
    return factory(level_key, obs_mode=mode, belief_provider=provider, seed=seed)


def build_eval_set(
    level_key: str,
    split: str,
    *,
    n_episodes: int | None = None,
    n_weeks: int | None = None,
) -> EvalSet:
    """Build the fixed evaluation set for a report level and split."""
    env_level, weeks = level_shape(level_key)
    weeks = weeks if n_weeks is None else int(n_weeks)
    if n_episodes is None:
        n_episodes = 10_000 if weeks == 1 else 2_000
    return build_split_set(
        split,
        level=env_level,
        n_weeks=weeks,
        n_episodes=int(n_episodes),
    )


def make_policy(model, algorithm: str):
    """Return the evaluation adapter for a loaded model."""
    if algorithm == "dqn":
        return DQNPolicy(model)
    if algorithm == "ppo":
        return PPOPolicy(model)
    if algorithm == "ppo_recurrent":
        assert_predict_integrity(model)
        return RecurrentPPOPolicy(model)
    raise ValueError(f"unknown algorithm {algorithm!r}")


def evaluate_model(
    model,
    algorithm: str,
    level_key: str,
    eval_set: EvalSet,
    *,
    obs_mode: str,
    policy_name: str,
    belief_settings: Mapping[str, Any] | None = None,
    seed: int = 0,
    verbose_every: int = 0,
) -> pd.DataFrame:
    """Run one model over every episode of ``eval_set``."""
    env = make_env(
        level_key,
        algorithm,
        obs_mode=obs_mode,
        seed=seed,
        belief_settings=belief_settings,
    )
    frame = run_policy(
        env,
        lambda: make_policy(model, algorithm),
        eval_set,
        policy_name=policy_name,
        verbose_every=verbose_every,
    )
    return frame


def _parse_reference(
    reference: str,
    level_key: str,
) -> tuple[str, dict[str, Any]]:
    """Map a reference name to a family and its parameters."""
    if reference == "random":
        return "random", {}
    if reference == "hindsight":
        return "hindsight", {}
    if reference == "threshold":
        return "threshold", {"theta": 2.0}
    if reference.startswith("threshold_"):
        return "threshold", {"theta": float(reference.removeprefix("threshold_"))}
    if reference == "fixed_slot":
        return "fixed_slot", {"slot": 4}
    if reference.startswith("fixed_slot_"):
        return "fixed_slot", {"slot": int(reference.removeprefix("fixed_slot_"))}
    if reference == "bayesian_known":
        if level_key != "L0":
            raise ValueError("bayesian_known needs the revealed pattern of level L0")
        return "bayesian", {"propagate_across_weeks": False, "known_pattern": True}
    if reference in {"bayesian_b1", "bayesian_a", "bayesian_b"}:
        if level_key in {"L0", "L1"} and reference != "bayesian_b1":
            raise ValueError(f"{reference} is a multi-week reference; use bayesian_b1")
        if level_key.startswith("L2") and reference == "bayesian_b1":
            raise ValueError("use bayesian_a or bayesian_b on L2")
        return "bayesian", {
            "propagate_across_weeks": reference != "bayesian_a"
        }
    raise KeyError(f"unknown reference {reference!r}")


def make_reference_factory(
    reference: str,
    level_key: str,
    *,
    random_seed: int = 0,
    random_episode_offset: int = 0,
    kappa: float | None = None,
) -> tuple[Any, str, BayesianPolicyStats | None]:
    """Build ``(factory, display_name, bayesian_stats)`` for a reference."""
    family, params = _parse_reference(reference, level_key)
    if family == "random":
        counter = {"episode": int(random_episode_offset)}

        def random_factory():
            index = counter["episode"]
            counter["episode"] += 1
            return RandomPolicy(seed=int(random_seed) + index)

        return random_factory, "random", None
    if family == "hindsight":
        return (lambda: HindsightPolicy()), "hindsight", None
    if family == "threshold":
        theta = float(params["theta"])
        return (
            lambda: ThresholdPolicy(theta=theta),
            f"threshold_{theta:.2f}",
            None,
        )
    if family == "fixed_slot":
        slot = int(params["slot"])
        return (
            lambda: FixedSlotPolicy(slot=slot),
            f"fixed_slot_{slot:02d}",
            None,
        )
    if family == "bayesian":
        stats = BayesianPolicyStats()
        propagate = bool(params["propagate_across_weeks"])
        selected_kappa = bayesian_kappa(level_key) if kappa is None else float(kappa)
        known = bool(params.get("known_pattern", False))
        display = reference
        return (
            lambda: BayesianPolicy(
                kappa=selected_kappa,
                n_trajectories=512,
                seed=0,
                purchase_sizing=False,
                propagate_across_weeks=propagate,
                known_pattern=known,
                stats=stats,
            ),
            display,
            stats,
        )
    raise AssertionError(f"unhandled reference family {family}")  # pragma: no cover


def evaluate_reference(
    reference: str,
    level_key: str,
    eval_set: EvalSet,
    *,
    policy_name: str | None = None,
    random_seed: int = 0,
    random_episode_offset: int = 0,
    kappa: float | None = None,
    verbose_every: int = 0,
) -> tuple[pd.DataFrame, str, BayesianPolicyStats | None]:
    """Run one reference policy over ``eval_set``."""
    env_level, _weeks = level_shape(level_key)
    # References do not read observations. Use the ordinary observation of the
    # level so the same environment construction path is exercised.
    obs_mode = "pattern_known" if env_level == "L0" else "min"
    env = make_env(level_key, "ppo", obs_mode=obs_mode)
    factory, display, stats = make_reference_factory(
        reference,
        level_key,
        random_seed=random_seed,
        random_episode_offset=random_episode_offset,
        kappa=kappa,
    )
    name = display if policy_name is None else policy_name
    frame = run_policy(
        env,
        factory,
        eval_set,
        policy_name=name,
        verbose_every=verbose_every,
    )
    return frame, display, stats


def score_frame(
    frame: pd.DataFrame,
    level_key: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate weekly rows into episode rows and the reported metrics."""
    _env_level, weeks = level_shape(level_key)
    episodes = aggregate_episodes(frame, n_weeks=weeks)
    summary = summarize_episodes(episodes)
    primary_is_profit = level_key in {"L0", "L1"}
    primary = (
        episodes["trading_profit"].to_numpy(dtype=np.float64)
        if primary_is_profit
        else episodes["terminal_wealth"].to_numpy(dtype=np.float64)
    )
    spent = float(frame["spent"].to_numpy(dtype=np.float64).sum())
    profit = float(frame["profit"].to_numpy(dtype=np.float64).sum())
    summary.update(
        {
            "n_episodes": int(len(episodes)),
            "mean_primary": float(
                summary["mean_trading_profit"]
                if primary_is_profit
                else summary["mean_terminal_wealth"]
            ),
            "mean_weekly_trading_profit": (
                float(summary["mean_trading_profit"]) if primary_is_profit else None
            ),
            "median_primary": float(np.median(primary)),
            "sd_primary": float(np.std(primary, ddof=1)) if len(primary) > 1 else float("nan"),
            "cvar5": float(
                summary[
                    "cvar5_trading_profit"
                    if primary_is_profit
                    else "cvar5_terminal_wealth"
                ]
            ),
            "purchase_frequency": float(summary["mean_purchase_frequency"]),
            "purchase_fraction": float(summary["mean_purchase_fraction"]),
            "roi": float(profit / spent) if spent > 0 else 0.0,
            "total_spent": spent,
            "total_profit": profit,
            "does_not_purchase": bool(
                np.all(episodes["n_purchase_weeks"].to_numpy() == 0)
            ),
            "positive_mean_trading_profit": bool(summary["mean_trading_profit"] > 0),
        }
    )
    return episodes, summary


def write_policy_result(
    folder: Path,
    *,
    policy_name: str,
    level_key: str,
    frame: pd.DataFrame,
    episodes: pd.DataFrame,
    summary: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Save compressed episode rows and the summary JSON for one policy."""
    folder.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(folder / "episodes.csv.gz", index=False, compression="gzip")
    payload = {
        **summary,
        "policy": policy_name,
        "level": level_key,
        **(extra or {}),
    }
    with (folder / "summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _parse_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the small policy-spec mapping used by the final runner."""
    name = str(spec["name"])
    level_key = str(spec["level"])
    level_shape(level_key)
    return {**spec, "name": name, "level": level_key}


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate one policy spec JSON and write its artifacts.

    This CLI is intentionally small. The full-size evaluation is orchestrated
    by a script that calls the functions above in parallel.
    """
    parser = argparse.ArgumentParser(description="Evaluate one policy on a fixed split.")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from turnip.train import load_model  # local import avoids a cycle

    spec = _parse_spec(json.loads(args.spec.read_text(encoding="utf-8")))
    level_key = spec["level"]
    eval_set = build_eval_set(level_key, args.split, n_episodes=args.n_episodes)
    started = time.perf_counter()
    extra: dict[str, Any] = {"dataset": eval_set.name, "scenario_seed": int(eval_set.seed)}
    if spec.get("kind", "rl") == "reference":
        frame, _display, stats = evaluate_reference(
            str(spec["reference"]),
            level_key,
            eval_set,
            policy_name=spec["name"],
            random_seed=int(spec.get("seed", 0)),
        )
        if stats is not None:
            extra["bayesian_stats"] = {
                "prediction_calls": stats.prediction_calls,
                "prior_propagations": stats.prior_propagations,
                "stationary_recoveries": stats.stationary_recoveries,
                "zero_posterior_events": stats.zero_posterior_events,
            }
        extra["privileged"] = spec["reference"] == "hindsight"
        extra["deployable"] = spec["reference"] != "hindsight"
    else:
        model = load_model(
            str(spec["algorithm"]),
            Path(spec["model_path"]),
            make_env(
                level_key,
                str(spec["algorithm"]),
                obs_mode=spec["obs_mode"],
                seed=int(spec.get("seed", 0)),
                belief_settings=spec.get("belief_settings"),
            ),
        )
        frame = evaluate_model(
            model,
            str(spec["algorithm"]),
            level_key,
            eval_set,
            obs_mode=str(spec["obs_mode"]),
            policy_name=spec["name"],
            belief_settings=spec.get("belief_settings"),
            seed=int(spec.get("seed", 0)),
        )
        extra["seed"] = spec.get("seed")
        extra["algorithm"] = spec["algorithm"]
        extra["privileged"] = False
        extra["deployable"] = True
    episodes, summary = score_frame(frame, level_key)
    extra["seconds"] = time.perf_counter() - started
    write_policy_result(
        args.out,
        policy_name=spec["name"],
        level_key=level_key,
        frame=frame,
        episodes=episodes,
        summary=summary,
        extra=extra,
    )
    primary = (
        summary["mean_weekly_trading_profit"]
        if level_key in {"L0", "L1"}
        else summary["mean_terminal_wealth"]
    )
    print(f"{spec['name']}: primary={primary:.2f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
