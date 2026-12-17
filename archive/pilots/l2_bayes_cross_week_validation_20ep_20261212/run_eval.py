"""Smoke evaluation of cross-week Bayesian priors on 20 L2 episodes.

Sunday still buys the full budget. Hindsight is not involved. The script does
not train, load an RL model, or read the test split.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from turnip.bayes import BayesianPolicy, BayesianPolicyStats
from turnip.bayes.configurations import propagate_pattern_prior
from turnip.config import env_config_for
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.price_generator import N_SLOTS, PATTERN_NAMES
from turnip.rollout import RECORD_FIELDS

OUT = Path(__file__).resolve().parent
N_EPISODES = 20
N_WEEKS = 4
VALIDATION_SEED = 200_004
KAPPA = 0.9
N_TRAJECTORIES = 512
PREDICTION_SEED = 0


def _plain(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def main() -> None:
    started = time.perf_counter()
    targets = ("episodes.csv", "summary.json", "example_propagation.json", "metadata.json")
    existing = [name for name in targets if (OUT / name).exists()]
    if existing:
        raise RuntimeError(f"refusing to overwrite {existing}")

    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or eval_set.name != "validation_L2_4w":
        raise RuntimeError(f"unexpected set {eval_set.name} seed={eval_set.seed}")
    env = env_config_for("L2_4").to_env()
    stats = BayesianPolicyStats()
    rows: list[dict] = []
    example: dict | None = None

    for index, weeks in enumerate(eval_set.episodes()):
        obs, info = env.reset(options={"weeks": weeks})
        policy = BayesianPolicy(
            kappa=KAPPA,
            n_trajectories=N_TRAJECTORIES,
            seed=PREDICTION_SEED,
            stats=stats,
        )
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            phase = int(info["state"]["phase"])
            week_index = int(info["state"]["week_index"])
            filt = policy._filter
            if (
                example is None
                and phase == 0
                and week_index > 0
                and filt is not None
                and filt.next_slot == N_SLOTS
                and not filt.impossible
            ):
                posterior = filt.pattern_posterior()
                source_base = int(filt.base)
                target_base = int(info["state"]["base"])
                action = int(policy.act(obs, info))
                prior = policy._filter.pattern_posterior()
                expected = propagate_pattern_prior(posterior)
                if not np.allclose(prior, expected):
                    raise RuntimeError("propagated prior does not match the transition")
                example = {
                    "episode": index,
                    "source_week": week_index - 1,
                    "target_week": week_index,
                    "source_base": source_base,
                    "target_base": target_base,
                    "pattern_names": list(PATTERN_NAMES),
                    "pattern_posterior": [float(value) for value in posterior],
                    "propagated_prior": [float(value) for value in prior],
                }
            else:
                action = int(policy.act(obs, info))
            if phase == 0 and action != 4:
                raise RuntimeError(f"episode {index} Sunday action was {action}")
            obs, _reward, terminated, truncated, info = env.step(action)
        if truncated or not terminated:
            raise RuntimeError(f"episode {index} did not finish by termination")
        for record in env.week_log:
            row = {"policy": policy.name, "episode": index}
            row.update({field: record[field] for field in RECORD_FIELDS})
            rows.append(row)

    if example is None:
        raise RuntimeError("no completed week produced a propagable posterior")
    weekly = pd.DataFrame(rows)
    episodes = aggregate_episodes(weekly, n_weeks=N_WEEKS)
    summary = {key: _plain(value) for key, value in summarize_episodes(episodes).items()}
    transitions = N_EPISODES * (N_WEEKS - 1)
    if stats.prior_propagations + stats.stationary_recoveries != transitions:
        raise RuntimeError(
            f"propagations {stats.prior_propagations} plus recoveries "
            f"{stats.stationary_recoveries} do not equal {transitions} week boundaries"
        )

    episodes.to_csv(OUT / "episodes.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "example_propagation.json").write_text(json.dumps(example, indent=2), encoding="utf-8")
    metadata = {
        "dataset": eval_set.name,
        "split": "validation",
        "scenario_seed": int(eval_set.seed),
        "n_episodes": N_EPISODES,
        "n_weeks": N_WEEKS,
        "env": "L2_4",
        "kappa": KAPPA,
        "n_trajectories": N_TRAJECTORIES,
        "prediction_seed": PREDICTION_SEED,
        "sunday_action": 4,
        "prior_propagations": stats.prior_propagations,
        "stationary_recoveries": stats.stationary_recoveries,
        "zero_posterior_events": stats.zero_posterior_events,
        "prediction_calls": stats.prediction_calls,
        "example_episode": example["episode"],
        "example_source_week": example["source_week"],
        "total_runtime_seconds": time.perf_counter() - started,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "gymnasium": version("gymnasium"),
        },
        "rl_models_loaded": False,
        "test_split_accessed": False,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"mean_terminal_wealth={summary['mean_terminal_wealth']:.1f} "
        f"median={summary['median_terminal_wealth']:.1f} "
        f"mean_profit={summary['mean_trading_profit']:.1f} "
        f"losing={summary['losing_episode_share']:.3f} "
        f"cvar5_wealth={summary['cvar5_terminal_wealth']:.1f} "
        f"buy_freq={summary['mean_purchase_frequency']:.3f} "
        f"spoiled={summary['mean_spoiled']:.2f}",
        flush=True,
    )
    print(
        f"propagations={stats.prior_propagations} "
        f"recoveries={stats.stationary_recoveries} "
        f"zero_posterior={stats.zero_posterior_events} "
        f"predictions={stats.prediction_calls}",
        flush=True,
    )
    print(
        "example episode "
        f"{example['episode']} week {example['source_week']} posterior "
        f"{example['pattern_posterior']} -> week {example['target_week']} prior "
        f"{example['propagated_prior']}",
        flush=True,
    )
    print(f"total_seconds={metadata['total_runtime_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
