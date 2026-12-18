"""Build the final tables, paired comparisons, learning efficiency, and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from turnip.metrics import paired_episode_difference

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "final"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
SEEDS = (42, 43, 44, 45, 46)
PRIMARY_KEY = {
    "L0": "mean_weekly_trading_profit",
    "L1": "mean_weekly_trading_profit",
    "L2_4": "mean_terminal_wealth",
    "L2_12": "mean_terminal_wealth",
}
EPISODE_COLUMN = {
    "L0": "trading_profit",
    "L1": "trading_profit",
    "L2_4": "terminal_wealth",
    "L2_12": "terminal_wealth",
}
PREFIX = {"L0": "l0", "L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}


def _load_summaries() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted((ROOT / "policies").glob("*/*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = {
            key: value
            for key, value in payload.items()
            if not isinstance(value, (dict, list))
        }
        row["name"] = payload["policy"]
        row["level"] = payload["level"]
        row["kind"] = payload.get("kind")
        row["reference"] = payload.get("reference")
        row["label"] = payload.get("label")
        row["algorithm"] = payload.get("algorithm")
        row["seed"] = payload.get("seed")
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("no policy summaries found")
    frame["mean_primary"] = [
        row[PRIMARY_KEY[row["level"]]] for _, row in frame.iterrows()
    ]
    return frame


def _reference_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["kind"] == "reference"].copy()


def _main_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame["kind"] == "rl") & (frame["label"] == "main")].copy()


def _load_episodes(level: str) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for path in sorted((ROOT / "policies" / level).glob("*/episodes.csv.gz")):
        result[path.parent.name] = pd.read_csv(path)
    return result


def _equal_weight(
    frames: dict[str, pd.DataFrame], names: list[str], column: str
) -> pd.DataFrame:
    parts = []
    for name in names:
        part = frames[name][["episode", column]].copy()
        part = part.set_index("episode")
        parts.append(part.rename(columns={column: name}))
    merged = pd.concat(parts, axis=1)
    if merged.isna().any().any():
        raise ValueError("equal-weight seed frames do not share episode ids")
    merged["episode"] = merged.index
    merged[column] = merged[names].mean(axis=1).to_numpy()
    return merged[["episode", column]].reset_index(drop=True)


def _paired_row(
    *,
    level: str,
    policy: str,
    reference: str,
    column: str,
    left: pd.DataFrame,
    right: pd.DataFrame,
    kind: str,
) -> dict[str, Any]:
    result = paired_episode_difference(
        left, right, column=column, n_boot=2000, seed=9001
    )
    return {
        "level": level,
        "policy": policy,
        "reference": reference,
        "column": column,
        "kind": kind,
        **result,
    }


def _paired_comparisons(
    frame: pd.DataFrame, episodes: dict[str, dict[str, pd.DataFrame]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for level in LEVELS:
        frames = episodes[level]
        column = EPISODE_COLUMN[level]
        prefix = PREFIX[level]
        bayes = _bayes_name(level)
        references = {
            "threshold": _threshold_name(level),
            "bayesian": bayes,
            "hindsight": f"{prefix}_hindsight",
            "random": f"{prefix}_random",
        }
        level_frame = frame[frame["level"] == level]
        main = level_frame[
            (level_frame["kind"] == "rl") & (level_frame["label"] == "main")
        ]
        for _, row in main.iterrows():
            policy = row["name"]
            for reference_label, reference in references.items():
                if policy in frames and reference in frames:
                    rows.append(
                        _paired_row(
                            level=level,
                            policy=policy,
                            reference=reference_label,
                            column=column,
                            left=frames[policy],
                            right=frames[reference],
                            kind="one_seed",
                        )
                    )
        # Equal-weight across the five seeds of each algorithm.
        equal_policies: dict[str, pd.DataFrame] = {}
        for algorithm in ALGORITHMS:
            names = [
                f"{prefix}_{algorithm}_seed{seed}"
                for seed in SEEDS
                if f"{prefix}_{algorithm}_seed{seed}" in frames
            ]
            if len(names) != len(SEEDS):
                continue
            equal = _equal_weight(frames, names, column)
            label = f"{prefix}_{algorithm}_equal_weight"
            equal_policies[algorithm] = equal
            for reference_label, reference in references.items():
                if reference in frames:
                    rows.append(
                        _paired_row(
                            level=level,
                            policy=label,
                            reference=reference_label,
                            column=column,
                            left=equal,
                            right=frames[reference],
                            kind="equal_weight",
                        )
                    )
        # Recurrent PPO versus memoryless PPO, seed by seed and equal-weight.
        for seed in SEEDS:
            rec = f"{prefix}_ppo_recurrent_seed{seed}"
            mem = f"{prefix}_ppo_seed{seed}"
            if rec in frames and mem in frames:
                rows.append(
                    _paired_row(
                        level=level,
                        policy=rec,
                        reference=mem,
                        column=column,
                        left=frames[rec],
                        right=frames[mem],
                        kind="memory_one_seed",
                    )
                )
        if "ppo" in equal_policies and "ppo_recurrent" in equal_policies:
            rows.append(
                _paired_row(
                    level=level,
                    policy=f"{prefix}_ppo_recurrent_equal_weight",
                    reference=f"{prefix}_ppo_equal_weight",
                    column=column,
                    left=equal_policies["ppo_recurrent"],
                    right=equal_policies["ppo"],
                    kind="memory_equal_weight",
                )
            )
        # Bayesian A versus Bayesian B on L2.
        if level.startswith("L2"):
            a = f"{prefix}_bayesian_a"
            b = f"{prefix}_bayesian_b"
            if a in frames and b in frames:
                rows.append(
                    _paired_row(
                        level=level,
                        policy=b,
                        reference=a,
                        column=column,
                        left=frames[b],
                        right=frames[a],
                        kind="bayesian_memory",
                    )
                )
        # L1 ablations versus their matching main policy on the same seeds.
        if level == "L1":
            ablation_map = {
                "ppo_hist": "ppo",
                "dqn_min": "dqn",
                "ppo_belief": "ppo",
                "dqn_belief": "dqn",
            }
            for ablation, main_algorithm in ablation_map.items():
                ablation_frames = {}
                main_frames = {}
                for seed in (42, 43, 44):
                    abl_name = f"l1_abl_{ablation}_seed{seed}"
                    main_name = f"l1_{main_algorithm}_seed{seed}"
                    if abl_name in frames and main_name in frames:
                        ablation_frames[seed] = frames[abl_name]
                        main_frames[seed] = frames[main_name]
                        rows.append(
                            _paired_row(
                                level=level,
                                policy=abl_name,
                                reference=main_name,
                                column=column,
                                left=frames[abl_name],
                                right=frames[main_name],
                                kind="ablation_one_seed",
                            )
                        )
                if len(ablation_frames) == 3:
                    rows.append(
                        _paired_row(
                            level=level,
                            policy=f"l1_abl_{ablation}_equal_weight",
                            reference=f"l1_{main_algorithm}_equal_weight_42_43_44",
                            column=column,
                            left=_equal_weight(
                                frames,
                                [f"l1_abl_{ablation}_seed{seed}" for seed in (42, 43, 44)],
                                column,
                            ),
                            right=_equal_weight(
                                frames,
                                [f"l1_{main_algorithm}_seed{seed}" for seed in (42, 43, 44)],
                                column,
                            ),
                            kind="ablation_equal_weight",
                        )
                    )
    return rows


def _bayes_name(level: str) -> str:
    suffix = {"L0": "bayesian_known", "L1": "bayesian_b1"}.get(level, "bayesian_b")
    return f"{PREFIX[level]}_{suffix}"


def _threshold_name(level: str) -> str:
    prefix = PREFIX[level]
    sweep = REPO / "results" / "threshold_sweep" / "summary.json"
    theta = 2.0
    if sweep.exists():
        theta = float(json.loads(sweep.read_text(encoding="utf-8"))["best_theta"])
    return f"{prefix}_threshold_{theta:.2f}"


def _across_seeds(frame: pd.DataFrame) -> dict[str, Any]:
    main = _main_rows(frame)
    payload: dict[str, Any] = {}
    for level in LEVELS:
        level_rows = main[main["level"] == level]
        payload[level] = {}
        for algorithm in ALGORITHMS:
            rows = level_rows[level_rows["algorithm"] == algorithm].sort_values("seed")
            if rows.empty:
                continue
            values = rows["mean_primary"].to_numpy(dtype=np.float64)
            profit = rows["mean_trading_profit"].to_numpy(dtype=np.float64)
            payload[level][algorithm] = {
                "seeds": [int(v) for v in rows["seed"]],
                "seed_means": [float(v) for v in values],
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                "min": float(values.min()),
                "max": float(values.max()),
                "mean_trading_profit": float(profit.mean()),
                "mean_of_seed_medians": float(rows["median_primary"].mean()),
                "seeds_that_purchase": int(
                    (rows["purchase_frequency"].to_numpy(dtype=np.float64) > 0).sum()
                ),
                "seeds_with_positive_mean_trading_profit": int(
                    (rows["mean_trading_profit"].to_numpy(dtype=np.float64) > 0).sum()
                ),
            }
    return payload


def _learning_efficiency(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_path = ROOT / "validation_references.json"
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.exists()
        else {}
    )
    rows: list[dict[str, Any]] = []
    for level in LEVELS:
        primary = PRIMARY_KEY[level]
        bayes_value = None
        level_validation = validation.get(level, {})
        bayes_suffix = _bayes_name(level).removeprefix(PREFIX[level] + "_")
        for key, summary in level_validation.items():
            if key.endswith(bayes_suffix):
                bayes_value = summary.get(primary)
                break
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                curve_path = (
                    REPO
                    / "results"
                    / "train"
                    / "final"
                    / level
                    / algorithm
                    / f"seed{seed}"
                    / "curves.csv"
                )
                if not curve_path.exists():
                    continue
                curve = pd.read_csv(curve_path)
                if curve.empty or primary not in curve:
                    continue
                values = curve[primary].to_numpy(dtype=np.float64)
                final = float(values[-1])
                steps_final = _first_step(curve["step"], values, final)
                steps_bayes = (
                    _first_step(curve["step"], values, bayes_value)
                    if bayes_value is not None
                    else None
                )
                rows.append(
                    {
                        "level": level,
                        "algorithm": algorithm,
                        "seed": seed,
                        "final_validation": final,
                        "bayesian_validation": bayes_value,
                        "steps_to_95pct_final": steps_final,
                        "steps_to_95pct_bayesian": steps_bayes,
                        "curve_points": int(len(curve)),
                    }
                )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, detail
    summary_rows = []
    for (level, algorithm), group in detail.groupby(["level", "algorithm"]):
        final_steps = group["steps_to_95pct_final"].dropna()
        bayes_steps = group["steps_to_95pct_bayesian"].dropna()
        summary_rows.append(
            {
                "level": level,
                "algorithm": algorithm,
                "n_seeds": int(len(group)),
                "final_validation_mean": float(group["final_validation"].mean()),
                "steps_to_95pct_final_mean": float(final_steps.mean())
                if len(final_steps)
                else None,
                "steps_to_95pct_final_min": float(final_steps.min())
                if len(final_steps)
                else None,
                "steps_to_95pct_final_max": float(final_steps.max())
                if len(final_steps)
                else None,
                "seeds_reaching_95pct_final": int(len(final_steps)),
                "steps_to_95pct_bayesian_mean": float(bayes_steps.mean())
                if len(bayes_steps)
                else None,
                "seeds_reaching_95pct_bayesian": int(len(bayes_steps)),
            }
        )
    summary_frame = pd.DataFrame(summary_rows)
    if not summary_frame.empty:
        summary_frame["_level"] = summary_frame["level"].map(
            {level: index for index, level in enumerate(LEVELS)}
        )
        summary_frame["_algorithm"] = summary_frame["algorithm"].map(
            {algorithm: index for index, algorithm in enumerate(ALGORITHMS)}
        )
        summary_frame = summary_frame.sort_values(
            ["_level", "_algorithm"]
        ).drop(columns=["_level", "_algorithm"])
    return detail, summary_frame


def _first_step(steps: pd.Series, values: np.ndarray, target: float | None) -> float | None:
    if target is None or not np.isfinite(target) or target <= 0:
        return None
    threshold = 0.95 * float(target)
    hits = np.flatnonzero(values >= threshold)
    if hits.size == 0:
        return None
    return float(steps.to_numpy()[hits[0]])


def _tuning_summary() -> pd.DataFrame:
    rows = []
    for path in sorted((REPO / "results" / "tuning").glob("*/*/best_config.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        effective = payload.get("effective", {})
        trials_csv = path.parent / "trials.csv"
        n_trials = payload.get("n_trials")
        if n_trials is None and trials_csv.exists():
            n_trials = len(pd.read_csv(trials_csv))
        rows.append(
            {
                "level": payload["level"],
                "algorithm": payload["algorithm"],
                "best_trial": payload["trial_number"],
                "best_value": payload["value"],
                "n_trials_requested": n_trials,
                "n_trials_planned": payload.get("n_trials_planned"),
                "n_trials_completed": payload.get("n_trials_completed"),
                "time_limited": payload.get("time_limited"),
                "trial_steps": payload["trial_steps"],
                "n_validation_episodes": payload["n_validation_episodes"],
                "learning_rate": effective.get("learning_rate"),
                "gamma": effective.get("gamma"),
                "n_steps": effective.get("n_steps"),
                "batch_size": effective.get("batch_size"),
                "ent_coef": effective.get("ent_coef"),
                "net_arch": effective.get("net_arch"),
                "lstm_hidden_size": effective.get("lstm_hidden_size"),
                "n_lstm_layers": effective.get("n_lstm_layers"),
                "enable_critic_lstm": effective.get("enable_critic_lstm"),
                "shared_lstm": effective.get("shared_lstm"),
                "protocol": payload.get("protocol"),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["_level"] = frame["level"].map({level: index for index, level in enumerate(LEVELS)})
    frame["_algorithm"] = frame["algorithm"].map(
        {algorithm: index for index, algorithm in enumerate(ALGORITHMS)}
    )
    return frame.sort_values(["_level", "_algorithm"]).drop(columns=["_level", "_algorithm"])


def _training_cost() -> pd.DataFrame:
    rows = []
    for level in LEVELS:
        for algorithm in ALGORITHMS:
            run_dir = REPO / "results" / "train" / "final" / level / algorithm
            files = sorted(run_dir.glob("seed*/summary.json")) if run_dir.exists() else []
            if not files:
                continue
            runtimes = []
            steps = []
            eval_seconds = []
            for path in files:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("runtime_seconds") is not None:
                    runtimes.append(float(payload["runtime_seconds"]))
                if payload.get("actual_steps") is not None:
                    steps.append(float(payload["actual_steps"]))
                seed = path.parent.name.replace("seed", "")
                summary_path = (
                    ROOT
                    / "policies"
                    / level
                    / f"{PREFIX[level]}_{algorithm}_seed{seed}"
                    / "summary.json"
                )
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    if summary.get("seconds") is not None:
                        eval_seconds.append(float(summary["seconds"]))
            rows.append(
                {
                    "level": level,
                    "algorithm": algorithm,
                    "n_seeds": len(files),
                    "mean_training_seconds": float(np.mean(runtimes)) if runtimes else None,
                    "mean_steps": float(np.mean(steps)) if steps else None,
                    "mean_evaluation_seconds": float(np.mean(eval_seconds))
                    if eval_seconds
                    else None,
                }
            )
    return pd.DataFrame(rows)


def _ratios(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["ratio_to_bayesian_primary"] = np.nan
    frame["ratio_to_hindsight_primary"] = np.nan
    frame["ratio_to_bayesian_profit"] = np.nan
    frame["ratio_to_hindsight_profit"] = np.nan
    for level in LEVELS:
        mask = frame["level"] == level
        bayes = frame[(frame["level"] == level) & (frame["kind"] == "reference") & (
            frame["name"].str.endswith(_bayes_name(level))
        )]
        hindsight = frame[(frame["level"] == level) & (frame["name"].str.endswith("_hindsight"))]
        if bayes.empty or hindsight.empty:
            continue
        b = bayes.iloc[0]
        h = hindsight.iloc[0]
        primary = PRIMARY_KEY[level]
        frame.loc[mask, "ratio_to_bayesian_primary"] = (
            frame.loc[mask, primary] / b[primary] if b[primary] else np.nan
        )
        frame.loc[mask, "ratio_to_hindsight_primary"] = (
            frame.loc[mask, primary] / h[primary] if h[primary] else np.nan
        )
        frame.loc[mask, "ratio_to_bayesian_profit"] = (
            frame.loc[mask, "mean_trading_profit"] / b["mean_trading_profit"]
            if b["mean_trading_profit"]
            else np.nan
        )
        frame.loc[mask, "ratio_to_hindsight_profit"] = (
            frame.loc[mask, "mean_trading_profit"] / h["mean_trading_profit"]
            if h["mean_trading_profit"]
            else np.nan
        )
    return frame


def _ordering(frame: pd.DataFrame, validation: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for level in LEVELS:
        prefix = PREFIX[level]
        level_frame = frame[frame["level"] == level]
        primary = PRIMARY_KEY[level]
        ref = _reference_rows(level_frame)
        random_rows = ref[ref["name"] == f"{prefix}_random"]
        threshold_rows = ref[ref["name"] == _threshold_name(level)]
        bayes_rows = ref[ref["name"] == _bayes_name(level)]
        hindsight_rows = ref[ref["name"] == f"{prefix}_hindsight"]
        fixed_rows = ref[ref["name"].str.contains("_fixed_slot_")]
        if fixed_rows.empty:
            continue
        validation_name = None
        entry = (validation or {}).get(level, {}).get("best_fixed_slot")
        if isinstance(entry, dict) and entry.get("name"):
            slot = str(entry["name"]).rsplit("_", 1)[-1]
            validation_name = f"{prefix}_fixed_slot_{slot}"
        selected = (
            fixed_rows[fixed_rows["name"] == validation_name]
            if validation_name is not None
            else fixed_rows.iloc[0:0]
        )
        if selected.empty:
            selected = fixed_rows.loc[[fixed_rows[primary].idxmax()]]
        best_fixed = selected.iloc[0]
        values = {
            "random": float(random_rows.iloc[0][primary]) if len(random_rows) else None,
            "best_fixed": float(best_fixed[primary]),
            "best_fixed_slot_name": str(best_fixed["name"]),
            "threshold": float(threshold_rows.iloc[0][primary]) if len(threshold_rows) else None,
            "bayesian": float(bayes_rows.iloc[0][primary]) if len(bayes_rows) else None,
            "hindsight": float(hindsight_rows.iloc[0][primary]) if len(hindsight_rows) else None,
        }
        ordered = all(
            values[left] is not None
            and values[right] is not None
            and values[left] < values[right]
            for left, right in (
                ("random", "best_fixed"),
                ("best_fixed", "threshold"),
                ("bayesian", "hindsight"),
            )
        ) and (
            values["threshold"] is not None
            and values["bayesian"] is not None
            and values["threshold"] <= values["bayesian"]
        )
        payload[level] = {**values, "expected_order_holds": bool(ordered)}
    return payload


def _gate_checks(
    frame: pd.DataFrame,
    across: dict[str, Any],
    paired: pd.DataFrame,
) -> dict[str, Any]:
    checks: dict[str, Any] = {"L0_ratio_to_bayesian": {}}
    for algorithm in ALGORITHMS:
        entry = across.get("L0", {}).get(algorithm)
        if not entry:
            continue
        bayes_rows = frame[
            (frame["level"] == "L0")
            & (frame["name"] == _bayes_name("L0"))
        ]
        if bayes_rows.empty:
            continue
        bayes_mean = float(bayes_rows.iloc[0]["mean_primary"])
        ratio = float(entry["mean"]) / bayes_mean if bayes_mean else float("nan")
        checks["L0_ratio_to_bayesian"][algorithm] = {
            "mean_primary": float(entry["mean"]),
            "bayesian_mean": bayes_mean,
            "ratio": ratio,
            "at_least_80_percent": bool(ratio >= 0.8),
        }
    for key, level, kind, policy, reference in (
        ("L1_dqn_beats_threshold", "L1", "equal_weight", "l1_dqn_equal_weight", "threshold"),
        (
            "L1_recurrent_beats_memoryless_ppo",
            "L1",
            "memory_equal_weight",
            "l1_ppo_recurrent_equal_weight",
            "l1_ppo_equal_weight",
        ),
    ):
        rows = paired[
            (paired["level"] == level)
            & (paired["kind"] == kind)
            & (paired["policy"] == policy)
            & (paired["reference"] == reference)
        ]
        if rows.empty:
            continue
        record = rows.iloc[0]
        checks[key] = {
            "mean_diff": float(record["mean_diff"]),
            "ci95_lo": float(record["ci95_lo"]),
            "ci95_hi": float(record["ci95_hi"]),
            "pass": bool(float(record["ci95_lo"]) > 0),
        }
    checks["L1_all_agents_stable"] = {
        "purchase_seeds": {
            algorithm: int(across.get("L1", {}).get(algorithm, {}).get("seeds_that_purchase", 0))
            for algorithm in ALGORITHMS
        }
    }
    return checks


def _bar_primary(frame: pd.DataFrame, level: str, path: Path) -> None:
    primary = PRIMARY_KEY[level]
    main = _main_rows(frame[frame["level"] == level])
    ref = _reference_rows(frame[frame["level"] == level])
    prefix = PREFIX[level]
    labels: list[str] = []
    means: list[float] = []
    errors: list[float] = []
    for algorithm in ALGORITHMS:
        rows = main[main["algorithm"] == algorithm]
        if rows.empty:
            continue
        labels.append(algorithm.replace("_", " "))
        means.append(float(rows[primary].mean()))
        errors.append(float(rows[primary].std(ddof=1)) if len(rows) > 1 else 0.0)
    for label, name in (
        ("threshold", _threshold_name(level)),
        ("Bayesian", _bayes_name(level)),
        ("hindsight", f"{prefix}_hindsight"),
        ("random", f"{prefix}_random"),
    ):
        rows = ref[ref["name"] == name]
        if not rows.empty:
            labels.append(label)
            means.append(float(rows.iloc[0][primary]))
            errors.append(0.0)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974", "#64b5cd", "#999999"]
    ax.bar(labels, means, yerr=errors, capsize=3, color=colors[: len(labels)])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel(primary.replace("_", " "))
    ax.set_title(f"{level} held-out test: mean " + ("weekly trading profit" if level in {"L0", "L1"} else "terminal wealth") + " (RL mean ± SD across seeds)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _learning_curves(level: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    primary = PRIMARY_KEY[level]
    plotted = False
    for algorithm, color in zip(
        ALGORITHMS, ("#4c72b0", "#55a868", "#c44e52"), strict=True
    ):
        curves = []
        for seed in SEEDS:
            curve_path = (
                REPO
                / "results"
                / "train"
                / "final"
                / level
                / algorithm
                / f"seed{seed}"
                / "curves.csv"
            )
            if curve_path.exists():
                curve = pd.read_csv(curve_path)
                if not curve.empty and primary in curve:
                    curves.append(curve[["step", primary]])
        if not curves:
            continue
        series = []
        for index, curve in enumerate(curves):
            series.append(
                curve.set_index("step")[primary].rename(f"seed_{index}")
            )
        merged = pd.concat(series, axis=1).sort_index()
        mean = merged.mean(axis=1)
        sd = merged.std(axis=1, ddof=1) if len(curves) > 1 else 0.0
        ax.plot(merged.index, mean, color=color, label=algorithm.replace("_", " "))
        if len(curves) > 1:
            ax.fill_between(
                merged.index, mean - sd, mean + sd, color=color, alpha=0.15
            )
        plotted = True
    ax.set_xlabel("environment steps")
    ax.set_ylabel(primary.replace("_", " "))
    ax.set_title(f"{level} validation learning curves (mean ± SD over seeds)")
    if plotted:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _ablation_figure(frame: pd.DataFrame, path: Path) -> None:
    groups = [
        ("PPO min", "l1_ppo"),
        ("PPO+hist", "l1_abl_ppo_hist"),
        ("DQN hist", "l1_dqn"),
        ("DQN min", "l1_abl_dqn_min"),
        ("PPO+belief", "l1_abl_ppo_belief"),
        ("DQN+belief", "l1_abl_dqn_belief"),
    ]
    labels = []
    values = []
    errors = []
    for label, name_prefix in groups:
        rows = frame[
            (frame["level"] == "L1")
            & (frame["name"].str.startswith(name_prefix + "_seed"))
        ]
        if rows.empty:
            continue
        labels.append(label)
        values.append(float(rows["mean_primary"].mean()))
        errors.append(
            float(rows["mean_primary"].std(ddof=1)) if len(rows) > 1 else 0.0
        )
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(labels, values, yerr=errors, capsize=3, color="#4c72b0")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("mean weekly trading profit")
    ax.set_title("L1 ablations: observation and memory components (mean ± SD)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _forest(paired: pd.DataFrame, level: str, path: Path) -> None:
    subset = paired[
        (paired["level"] == level)
        & (paired["kind"] == "equal_weight")
        & (paired["reference"].isin(["threshold", "bayesian"]))
    ].copy()
    if subset.empty:
        return
    prefix = PREFIX[level]
    labels = [
        f"{row['policy'].replace(prefix + '_', '').replace('_equal_weight', '')} vs {row['reference']}"
        for _, row in subset.iterrows()
    ]
    y = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=(7.0, 0.35 * len(subset) + 1.8))
    ax.errorbar(
        subset["mean_diff"],
        y,
        xerr=[
            subset["mean_diff"] - subset["ci95_lo"],
            subset["ci95_hi"] - subset["mean_diff"],
        ],
        fmt="o",
        capsize=3,
        color="#4c72b0",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("paired mean difference in " + EPISODE_COLUMN[level])
    ax.set_title(f"{level}: seeded-policy mean vs reference (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    frame = _ratios(_load_summaries())
    frame.to_csv(TABLES / "per_policy.csv", index=False)
    (TABLES / "all_summaries.json").write_text(
        json.dumps(
            frame.set_index("name").drop(
                columns=["name"], errors="ignore"
            ).to_dict(orient="index"),
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    across = _across_seeds(frame)
    (TABLES / "across_seeds.json").write_text(
        json.dumps(across, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    across_rows = []
    for level, algorithms in across.items():
        for algorithm, values in algorithms.items():
            across_rows.append(
                {
                    "level": level,
                    "algorithm": algorithm,
                    **{key: value for key, value in values.items() if key != "seed_means"},
                    "seed_means": json.dumps(values["seed_means"]),
                }
            )
    pd.DataFrame(across_rows).to_csv(TABLES / "across_seeds.csv", index=False)

    episodes = {level: _load_episodes(level) for level in LEVELS}
    paired_rows = _paired_comparisons(frame, episodes)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(TABLES / "paired_comparisons.csv", index=False)
    (TABLES / "paired_comparisons.json").write_text(
        json.dumps(paired_rows, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    detail, learning_summary = _learning_efficiency(frame)
    detail.to_csv(TABLES / "learning_efficiency.csv", index=False)
    learning_summary.to_csv(TABLES / "learning_efficiency_summary.csv", index=False)
    if not learning_summary.empty:
        learning_summary.to_json(
            TABLES / "learning_efficiency_summary.json",
            orient="records",
            indent=2,
        )

    validation_path = ROOT / "validation_references.json"
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.exists()
        else {}
    )
    ordering = _ordering(frame, validation)
    (TABLES / "ordering_check.json").write_text(
        json.dumps(ordering, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate2 = _gate_checks(frame, across, paired)
    (TABLES / "gate2_checks.json").write_text(
        json.dumps(gate2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tuning = _tuning_summary()
    tuning.to_csv(TABLES / "tuning_summary.csv", index=False)
    training_cost = _training_cost()
    training_cost.to_csv(TABLES / "training_cost.csv", index=False)

    for level in LEVELS:
        _bar_primary(frame, level, FIGURES / f"{PREFIX[level]}_primary.png")
        _learning_curves(level, FIGURES / f"{PREFIX[level]}_learning_curves.png")
        _forest(paired, level, FIGURES / f"{PREFIX[level]}_paired_effects.png")
    _ablation_figure(frame, FIGURES / "l1_ablations.png")
    print(
        json.dumps(
            {
                "policies": int(len(frame)),
                "paired_rows": int(len(paired)),
                "learning_rows": int(len(detail)),
                "ordering": ordering,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
