"""Unified L2 validation. Evaluation only: no training and no test split.

Saved RL, threshold, and hindsight episode tables are reused. Bayesian A and
Bayesian B are scored on all 100 validation episodes. Bayesian C is a
purchase-sizing diagnostic on the first 20 episodes only.
"""

from __future__ import annotations

import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from turnip.agents.ppo import make_train_env
from turnip.bayes.policy import BayesianPolicy, BayesianPolicyStats
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, paired_episode_difference, summarize_episodes
from turnip.rollout import RECORD_FIELDS

OUT = Path(__file__).resolve().parent
EVAL = OUT.parent
N_EPISODES = 100
N_WEEKS = 4
INITIAL_WEALTH = 100_000
EXTERNAL_INCOME = 15_000
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 200_004
PURCHASE_EPISODES = 20
REFERENCES = {
    "threshold": 398_522.77,
    "dqn": 333_701.9,
    "dqn_curriculum": 349_364.85,
    "ppo": 115_000.0,
    "ppo_curriculum": 115_000.0,
    "ppo_recurrent": 461_622.41,
    "ppo_recurrent_curriculum": 115_000.0,
    "hindsight_full_buy": 1_542_151.18,
}
SOURCES = {
    "threshold": EVAL / "l2_episode_metrics_validation_100ep_20261212" / "episodes.csv",
    "hindsight_full_buy": EVAL / "l2_episode_metrics_validation_100ep_20261212" / "episodes.csv",
    "dqn": EVAL / "l2_dqn_direct_200k_validation_100ep_20261212" / "episodes_final.csv",
    "dqn_curriculum": EVAL
    / "l2_dqn_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "episodes_final.csv",
    "ppo": EVAL / "l2_ppo_direct_200k_validation_100ep_20261212" / "episodes_final.csv",
    "ppo_curriculum": EVAL
    / "l2_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "episodes_final.csv",
    "ppo_recurrent": EVAL
    / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212"
    / "episodes_final.csv",
    "ppo_recurrent_curriculum": EVAL
    / "l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "episodes_corrected_final.csv",
}
SOURCE_CONFIGS = {
    "threshold": EVAL / "l2_episode_metrics_validation_100ep_20261212" / "metadata.json",
    "hindsight_full_buy": EVAL / "l2_episode_metrics_validation_100ep_20261212" / "metadata.json",
    "dqn": EVAL / "l2_dqn_direct_200k_validation_100ep_20261212" / "config.json",
    "dqn_curriculum": EVAL
    / "l2_dqn_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "config.json",
    "ppo": EVAL / "l2_ppo_direct_200k_validation_100ep_20261212" / "config.json",
    "ppo_curriculum": EVAL
    / "l2_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "config.json",
    "ppo_recurrent": EVAL / "l2_recurrent_ppo_direct_200k_validation_100ep_20261212" / "config.json",
    "ppo_recurrent_curriculum": EVAL
    / "l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
    / "config.json",
}
DEPLOYABLE = (
    "threshold",
    "bayesian_a",
    "bayesian_b",
    "dqn",
    "dqn_curriculum",
    "ppo",
    "ppo_curriculum",
    "ppo_recurrent",
    "ppo_recurrent_curriculum",
)
SUMMARY_COLUMNS = (
    "policy",
    "n_episodes",
    "mean_terminal_wealth",
    "median_terminal_wealth",
    "sd_terminal_wealth",
    "mean_trading_profit",
    "losing_episode_share",
    "cvar5_terminal_wealth",
    "mean_purchase_frequency",
    "mean_purchase_fraction",
    "mean_spoiled",
    "never_purchases",
    "role",
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())


def _plain(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _load_saved(policy: str) -> pd.DataFrame:
    path = SOURCES[policy]
    frame = pd.read_csv(path)
    if policy not in set(frame["policy"].astype(str)):
        raise RuntimeError(f"{path} has no rows for {policy}")
    selected = frame.loc[frame["policy"].astype(str) == policy].copy()
    selected["policy"] = policy
    selected["episode"] = selected["episode"].astype(int)
    return selected.sort_values("episode").reset_index(drop=True)


def _verify_saved(policy: str, frame: pd.DataFrame) -> dict:
    config = json.loads(SOURCE_CONFIGS[policy].read_text(encoding="utf-8"))
    dataset = config.get("dataset")
    scenario_seed = config.get("scenario_seed")
    if dataset != "validation_L2_4w" or int(scenario_seed) != 200_004:
        raise RuntimeError(f"{policy} config is {dataset} seed {scenario_seed}")
    if frame["episode"].tolist() != list(range(N_EPISODES)):
        raise RuntimeError(f"{policy} episode ids are not 0..99")
    if not (frame["n_weeks"] == N_WEEKS).all():
        raise RuntimeError(f"{policy} is not a four-week table")
    if not (frame["initial_wealth"] == INITIAL_WEALTH).all():
        raise RuntimeError(f"{policy} initial wealth is not {INITIAL_WEALTH}")
    if not (frame["external_income"] == EXTERNAL_INCOME).all():
        raise RuntimeError(f"{policy} external income is not {EXTERNAL_INCOME}")
    mean_wealth = float(frame["terminal_wealth"].mean())
    reference = REFERENCES[policy]
    if abs(mean_wealth - reference) > 0.05:
        raise RuntimeError(f"{policy} mean wealth {mean_wealth} differs from {reference}")
    if policy == "ppo_recurrent_curriculum":
        corrected = json.loads(
            (
                EVAL
                / "l2_recurrent_ppo_curriculum_sell100k_full100k_validation_100ep_20261212"
                / "corrected_final_evaluation.json"
            ).read_text(encoding="utf-8")
        )
        corrected_mean = float(corrected["metrics"]["mean_terminal_wealth"])
        if abs(mean_wealth - corrected_mean) > 0.05:
            raise RuntimeError("corrected recurrent curriculum table does not match its evaluation file")
    return {
        "policy": policy,
        "source": str(SOURCES[policy]),
        "config": str(SOURCE_CONFIGS[policy]),
        "dataset": dataset,
        "scenario_seed": int(scenario_seed),
        "n_episodes": int(len(frame)),
        "n_weeks": N_WEEKS,
        "initial_wealth": INITIAL_WEALTH,
        "external_income": EXTERNAL_INCOME,
        "mean_terminal_wealth": mean_wealth,
        "authoritative": policy != "ppo_recurrent_curriculum"
        or SOURCES[policy].name == "episodes_corrected_final.csv",
    }


def _summary_row(policy: str, frame: pd.DataFrame, role: str) -> dict:
    summary = summarize_episodes(frame)
    row = {"policy": policy, "role": role}
    row.update({key: _plain(value) for key, value in summary.items()})
    row["never_purchases"] = bool(summary["mean_purchase_frequency"] == 0.0)
    return row


def _bayesian_policy(name: str) -> BayesianPolicy:
    common = {
        "kappa": 0.9,
        "n_trajectories": 512,
        "seed": 0,
        "stats": BayesianPolicyStats(),
    }
    if name == "bayesian_a":
        return BayesianPolicy(propagate_across_weeks=False, purchase_sizing=False, **common)
    if name == "bayesian_b":
        return BayesianPolicy(propagate_across_weeks=True, purchase_sizing=False, **common)
    if name == "bayesian_c":
        return BayesianPolicy(
            propagate_across_weeks=True,
            purchase_sizing=True,
            n_purchase_trajectories=16,
            n_purchase_inner=32,
            purchase_seed=0,
            **common,
        )
    raise ValueError(name)


def _sunday_row(name: str, episode: int, week_index: int, action: int, policy: BayesianPolicy) -> dict:
    row = {
        "policy": name,
        "episode": episode,
        "week_index": week_index,
        "sunday_action": action,
    }
    decision = policy.last_purchase
    if decision is None:
        return row
    chosen = decision.evaluations[decision.action]
    row.update(
        {
            "quantity": chosen.quantity,
            "spent": chosen.spent,
            "expected_profit": chosen.expected_profit,
            "estimated_margin": (chosen.expected_profit / chosen.spent) if chosen.spent else None,
            "objective": decision.objective,
            "horizon": decision.horizon,
        }
    )
    for evaluation in decision.evaluations:
        row[f"expected_profit_action_{evaluation.action}"] = evaluation.expected_profit
    return row


def _run_bayesian(name: str, n_episodes: int, eval_set) -> dict:
    marker = OUT / f"{name}.json"
    if marker.exists():
        print(f"reuse {name}", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))
    env = make_train_env("L2")
    policy = _bayesian_policy(name)
    week_rows: list[dict] = []
    sunday_rows: list[dict] = []
    episode_seconds: list[float] = []
    started = time.perf_counter()
    for index, weeks in enumerate(eval_set.episodes()):
        if index >= n_episodes:
            break
        episode_started = time.perf_counter()
        _obs, info = env.reset(options={"weeks": weeks})
        policy.reset(info)
        terminated = truncated = False
        while not (terminated or truncated):
            phase = int(info["state"]["phase"])
            week_index = int(info["state"]["week_index"])
            action = int(policy.act(np.asarray(_obs), info))
            if phase == 0:
                sunday_rows.append(_sunday_row(name, index, week_index, action, policy))
            _obs, _reward, terminated, truncated, info = env.step(action)
        if truncated or not terminated or len(env.week_log) != N_WEEKS:
            raise RuntimeError(f"{name} episode {index} did not finish as four weeks")
        for record in env.week_log:
            row = {"policy": name, "episode": index}
            row.update({field: record[field] for field in RECORD_FIELDS})
            week_rows.append(row)
        episode_seconds.append(time.perf_counter() - episode_started)
        if (index + 1) % 10 == 0:
            print(f"{name} {index + 1}/{n_episodes}", flush=True)
    episodes = aggregate_episodes(pd.DataFrame(week_rows), n_weeks=N_WEEKS)
    if not (episodes["initial_wealth"] == INITIAL_WEALTH).all():
        raise RuntimeError(f"{name} initial wealth drifted")
    if not (episodes["external_income"] == EXTERNAL_INCOME).all():
        raise RuntimeError(f"{name} external income drifted")
    sundays = pd.DataFrame(sunday_rows)
    payload = {
        "policy": name,
        "n_episodes": n_episodes,
        "dataset": eval_set.name,
        "scenario_seed": int(eval_set.seed),
        "kappa": 0.9,
        "n_trajectories": 512,
        "prediction_seed": 0,
        "propagate_across_weeks": name != "bayesian_a",
        "purchase_sizing": name == "bayesian_c",
        "n_purchase_trajectories": 16 if name == "bayesian_c" else None,
        "n_purchase_inner": 32 if name == "bayesian_c" else None,
        "purchase_seed": 0 if name == "bayesian_c" else None,
        "prior_propagations": policy.prior_propagations,
        "stationary_recoveries": policy.stationary_recoveries,
        "zero_posterior_events": policy.zero_posterior_events,
        "prediction_calls": policy.prediction_calls,
        "sunday_actions": [int((sundays["sunday_action"] == action).sum()) for action in range(5)],
        "episode_seconds": episode_seconds,
        "runtime_seconds": time.perf_counter() - started,
        "metrics": _summary_row(name, episodes, "deployable"),
    }
    _write_frame(OUT / f"episodes_{name}.csv", episodes)
    _write_frame(OUT / f"sundays_{name}.csv", sundays)
    _write_json(marker, payload)
    print(
        f"SAVED {name} wealth={payload['metrics']['mean_terminal_wealth']:.1f} "
        f"propagations={payload['prior_propagations']} seconds={payload['runtime_seconds']:.1f}",
        flush=True,
    )
    return payload


def _paired(left: pd.DataFrame, right: pd.DataFrame, comparison: str) -> dict:
    result = paired_episode_difference(
        left,
        right,
        column="terminal_wealth",
        n_boot=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    result["comparison"] = comparison
    result["difference"] = "terminal_wealth of the first policy minus the second"
    result["n_boot"] = BOOTSTRAP_RESAMPLES
    result["bootstrap_seed"] = BOOTSTRAP_SEED
    result["interval_meaning"] = (
        "Variation across these fixed validation episodes for fixed policies. "
        "Not variation across training seeds."
    )
    return {key: _plain(value) for key, value in result.items()}


def _plots(summary: pd.DataFrame) -> None:
    order = list(DEPLOYABLE) + ["hindsight_full_buy"]
    table = summary.set_index("policy").loc[order]
    labels = list(table.index)
    x = np.arange(len(labels))
    width = 0.38

    figure, axis = plt.subplots(figsize=(12, 5))
    axis.bar(x - width / 2, table["mean_terminal_wealth"], width, label="Mean")
    axis.bar(x + width / 2, table["median_terminal_wealth"], width, label="Median")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylabel("Terminal wealth (bells)")
    axis.set_title("L2 validation terminal wealth")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUT / "terminal_wealth_mean_median.png", dpi=120)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5))
    axis.bar(x, table["losing_episode_share"])
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylabel("Losing-episode share")
    axis.set_ylim(0, 1)
    axis.set_title("L2 validation losing episodes")
    figure.tight_layout()
    figure.savefig(OUT / "losing_episode_share.png", dpi=120)
    plt.close(figure)

    episodes = pd.read_csv(OUT / "unified_episodes.csv")
    figure, axis = plt.subplots(figsize=(12, 5))
    values = [
        episodes.loc[episodes["policy"] == policy, "terminal_wealth"].to_numpy() for policy in order
    ]
    axis.boxplot(values, tick_labels=labels, showfliers=False)
    axis.set_yscale("log")
    axis.tick_params(axis="x", rotation=35)
    axis.set_ylabel("Terminal wealth (bells, log scale)")
    axis.set_title("L2 validation terminal-wealth distributions")
    figure.tight_layout()
    figure.savefig(OUT / "terminal_wealth_distributions.png", dpi=120)
    plt.close(figure)

    pairs = (
        ("DQN", "dqn", "dqn_curriculum"),
        ("PPO", "ppo", "ppo_curriculum"),
        ("Recurrent PPO", "ppo_recurrent", "ppo_recurrent_curriculum"),
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(pairs))
    direct = [float(table.loc[left, "mean_terminal_wealth"]) for _label, left, _right in pairs]
    curriculum = [float(table.loc[right, "mean_terminal_wealth"]) for _label, _left, right in pairs]
    axis.bar(positions - width / 2, direct, width, label="Direct")
    axis.bar(positions + width / 2, curriculum, width, label="Curriculum")
    axis.set_xticks(positions, [label for label, _left, _right in pairs])
    axis.set_ylabel("Mean terminal wealth (bells)")
    axis.set_title("Direct versus curriculum on the same 100 episodes")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUT / "direct_versus_curriculum.png", dpi=120)
    plt.close(figure)


def main() -> None:
    if (OUT / "unified_summary.csv").exists():
        raise RuntimeError("unified summary already exists; refusing to repeat the evaluation")
    started = time.perf_counter()
    saved = {policy: _load_saved(policy) for policy in SOURCES}
    compatibility = [_verify_saved(policy, frame) for policy, frame in saved.items()]
    _write_json(
        OUT / "config.json",
        {
            "dataset": "validation_L2_4w",
            "scenario_seed": 200004,
            "n_episodes": N_EPISODES,
            "n_weeks": N_WEEKS,
            "initial_wealth": INITIAL_WEALTH,
            "external_income": EXTERNAL_INCOME,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "purchase_diagnostic_episodes": PURCHASE_EPISODES,
            "curriculum_recurrent_source": "episodes_corrected_final.csv",
            "superseded_recurrent_curriculum_not_used": "episodes_final.csv",
            "sources": compatibility,
            "test_split_accessed": False,
            "models_trained": False,
        },
    )
    _write_json(OUT / "scenario_compatibility.json", {"compatible": True, "policies": compatibility})

    eval_set = build_split_set("validation", level="L2", n_weeks=N_WEEKS, n_episodes=N_EPISODES)
    if eval_set.name != "validation_L2_4w" or int(eval_set.seed) != 200_004:
        raise RuntimeError(f"unexpected eval set {eval_set.name} seed {eval_set.seed}")
    bayes_a = _run_bayesian("bayesian_a", N_EPISODES, eval_set)
    bayes_b = _run_bayesian("bayesian_b", N_EPISODES, eval_set)
    bayes_c = _run_bayesian("bayesian_c", PURCHASE_EPISODES, eval_set)

    frames = dict(saved)
    frames["bayesian_a"] = pd.read_csv(OUT / "episodes_bayesian_a.csv")
    frames["bayesian_b"] = pd.read_csv(OUT / "episodes_bayesian_b.csv")
    unified = pd.concat(
        [frames[policy] for policy in list(DEPLOYABLE) + ["hindsight_full_buy"]],
        ignore_index=True,
    )
    _write_frame(OUT / "unified_episodes.csv", unified)

    rows = []
    for policy in DEPLOYABLE:
        role = "baseline" if policy == "threshold" else "deployable"
        rows.append(_summary_row(policy, frames[policy], role))
    rows.append(_summary_row("hindsight_full_buy", frames["hindsight_full_buy"], "privileged reference"))
    summary = pd.DataFrame(rows)[list(SUMMARY_COLUMNS)]
    _plots(summary)
    _write_frame(OUT / "unified_summary.csv", summary)

    comparisons = []
    threshold = frames["threshold"]
    for policy in DEPLOYABLE:
        if policy == "threshold":
            continue
        comparisons.append(_paired(frames[policy], threshold, f"{policy} minus threshold"))
    comparisons.extend(
        [
            _paired(frames["dqn_curriculum"], frames["dqn"], "curriculum DQN minus direct DQN"),
            _paired(frames["ppo_curriculum"], frames["ppo"], "curriculum PPO minus direct PPO"),
            _paired(
                frames["ppo_recurrent_curriculum"],
                frames["ppo_recurrent"],
                "curriculum Recurrent PPO minus direct Recurrent PPO",
            ),
            _paired(
                frames["ppo_recurrent"],
                frames["ppo"],
                "direct Recurrent PPO minus direct PPO",
            ),
            _paired(frames["bayesian_b"], frames["bayesian_a"], "Bayesian B minus Bayesian A"),
        ]
    )
    _write_json(OUT / "paired_comparisons.json", {"comparisons": comparisons})

    subset = PURCHASE_EPISODES
    diagnostic_frames = {
        "bayesian_a": frames["bayesian_a"].loc[frames["bayesian_a"]["episode"] < subset].copy(),
        "bayesian_b": frames["bayesian_b"].loc[frames["bayesian_b"]["episode"] < subset].copy(),
        "bayesian_c": pd.read_csv(OUT / "episodes_bayesian_c.csv"),
    }
    b_seconds = sum(bayes_b["episode_seconds"][:subset])
    diagnostic = {
        "n_episodes": subset,
        "episode_ids": list(range(subset)),
        "note": (
            "These 20-episode means are not comparable to policies scored on all 100 episodes."
        ),
        "summaries": [
            _summary_row(policy, diagnostic_frames[policy], "purchase-sizing diagnostic")
            for policy in ("bayesian_a", "bayesian_b", "bayesian_c")
        ],
        "paired_c_minus_b": _paired(
            diagnostic_frames["bayesian_c"],
            diagnostic_frames["bayesian_b"],
            "Bayesian C minus Bayesian B on episodes 0..19",
        ),
        "bayesian_c_sunday_actions": bayes_c["sunday_actions"],
        "bayesian_c_runtime_seconds": bayes_c["runtime_seconds"],
        "bayesian_b_first_20_runtime_seconds": b_seconds,
        "purchase_sizing_extra_seconds": bayes_c["runtime_seconds"] - b_seconds,
        "prior_propagations": {
            "bayesian_a": bayes_a["prior_propagations"],
            "bayesian_b": bayes_b["prior_propagations"],
            "bayesian_c": bayes_c["prior_propagations"],
        },
    }
    _write_json(OUT / "purchase_sizing_20ep.json", diagnostic)
    _plots(summary)
    runtime = {
        "wall_seconds": time.perf_counter() - started,
        "bayesian_a_seconds": bayes_a["runtime_seconds"],
        "bayesian_b_seconds": bayes_b["runtime_seconds"],
        "bayesian_c_seconds": bayes_c["runtime_seconds"],
        "purchase_sizing_extra_seconds": diagnostic["purchase_sizing_extra_seconds"],
        "versions": {"numpy": version("numpy"), "pandas": version("pandas"), "matplotlib": version("matplotlib")},
        "test_split_accessed": False,
        "models_trained": False,
    }
    _write_json(OUT / "runtime.json", runtime)
    print(f"DONE wall={runtime['wall_seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
