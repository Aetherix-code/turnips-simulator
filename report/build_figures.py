"""Build the compact figures used by the formatted report."""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "results" / "final"
TABLES = FINAL / "tables"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
PREFIX = {"L0": "l0", "L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}
PRIMARY = {
    "L0": "mean_weekly_trading_profit",
    "L1": "mean_weekly_trading_profit",
    "L2_4": "mean_terminal_wealth",
    "L2_12": "mean_terminal_wealth",
}
LABELS = {"L0": "L0 (known pattern)", "L1": "L1 (one week)", "L2_4": "L2 (4 weeks)", "L2_12": "L2 (12 weeks)"}


def _style() -> None:
    with contextlib.suppress(Exception):
        plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 9


def _threshold_theta() -> float:
    path = REPO / "results" / "threshold_sweep" / "summary.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["best_theta"])
    return 2.0


def _test_primary() -> None:
    frame = pd.read_csv(TABLES / "per_policy.csv")
    validation = (
        json.loads((FINAL / "validation_references.json").read_text(encoding="utf-8"))
        if (FINAL / "validation_references.json").exists()
        else {}
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        primary = PRIMARY[level]
        prefix = PREFIX[level]
        level_rows = frame[frame["level"] == level]
        labels = []
        means = []
        errors = []
        colors = []
        for algorithm, color in zip(ALGORITHMS, ("#4c72b0", "#55a868", "#c44e52"), strict=True):
            rows = level_rows[
                (level_rows["kind"] == "rl")
                & (level_rows["label"] == "main")
                & (level_rows["algorithm"] == algorithm)
            ]
            if rows.empty:
                continue
            labels.append(algorithm.replace("_", " "))
            means.append(float(rows[primary].mean()))
            errors.append(float(rows[primary].std(ddof=1)) if len(rows) > 1 else 0.0)
            colors.append(color)
        for label, name, color in (
            ("threshold", f"{prefix}_threshold_{_threshold_theta():.2f}", "#8172b3"),
            (
                "Bayesian",
                {"L0": f"{prefix}_bayesian_known", "L1": f"{prefix}_bayesian_b1"}.get(
                    level, f"{prefix}_bayesian_b"
                ),
                "#ccb974",
            ),
            ("hindsight", f"{prefix}_hindsight", "#64b5cd"),
            ("random", f"{prefix}_random", "#999999"),
        ):
            rows = level_rows[level_rows["name"] == name]
            if rows.empty:
                continue
            labels.append(label)
            means.append(float(rows.iloc[0][primary]))
            errors.append(0.0)
            colors.append(color)
        best_fixed = None
        level_validation = validation.get(level, {})
        entry = level_validation.get("best_fixed_slot")
        if isinstance(entry, dict):
            best_fixed = entry.get("name")
        if best_fixed:
            slot = best_fixed.rsplit("_", 1)[-1]
            name = f"{prefix}_fixed_slot_{slot}"
            rows = level_rows[level_rows["name"] == name]
            if not rows.empty:
                labels.append("best fixed")
                means.append(float(rows.iloc[0][primary]))
                errors.append(0.0)
                colors.append("#937860")
        ax.bar(labels, means, yerr=errors, capsize=2.5, color=colors)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(LABELS[level])
        ax.set_ylabel(primary.replace("_", " "))
        ax.tick_params(axis="x", rotation=32)
    fig.suptitle("Held-out test: primary metric (RL mean ± SD across five seeds; references single)")
    fig.tight_layout()
    fig.savefig(OUT / "test_primary_2x2.png", dpi=160)
    fig.savefig(OUT / "test_primary_2x2.pdf")
    plt.close(fig)


def _curves() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        primary = PRIMARY[level]
        plotted = False
        for algorithm, color in zip(ALGORITHMS, ("#4c72b0", "#55a868", "#c44e52"), strict=True):
            series = []
            for seed in (42, 43, 44, 45, 46):
                path = (
                    REPO
                    / "results"
                    / "train"
                    / "final"
                    / level
                    / algorithm
                    / f"seed{seed}"
                    / "curves.csv"
                )
                if path.exists():
                    curve = pd.read_csv(path)
                    if not curve.empty and primary in curve:
                        series.append(curve.set_index("step")[primary].rename(f"s{seed}"))
            if not series:
                continue
            merged = pd.concat(series, axis=1).sort_index()
            mean = merged.mean(axis=1)
            sd = merged.std(axis=1, ddof=1) if len(series) > 1 else 0.0
            ax.plot(merged.index, mean, color=color, label=algorithm.replace("_", " "))
            if len(series) > 1:
                ax.fill_between(merged.index, mean - sd, mean + sd, color=color, alpha=0.15)
            plotted = True
        ax.set_title(LABELS[level])
        ax.set_xlabel("environment steps")
        ax.set_ylabel(primary.replace("_", " "))
        if plotted:
            ax.legend(fontsize=8)
    fig.suptitle("Validation learning curves (mean ± SD over five seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves_2x2.png", dpi=160)
    fig.savefig(OUT / "learning_curves_2x2.pdf")
    plt.close(fig)


def _risk() -> None:
    frame = pd.read_csv(TABLES / "per_policy.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        prefix = PREFIX[level]
        level_rows = frame[frame["level"] == level]
        labels = []
        values = []
        colors = []
        for algorithm, color in zip(ALGORITHMS, ("#4c72b0", "#55a868", "#c44e52"), strict=True):
            rows = level_rows[
                (level_rows["kind"] == "rl")
                & (level_rows["label"] == "main")
                & (level_rows["algorithm"] == algorithm)
            ]
            if rows.empty:
                continue
            labels.append(algorithm.replace("_", " "))
            values.append(float(rows["losing_episode_share"].mean()))
            colors.append(color)
        for label, name, color in (
            ("threshold", f"{prefix}_threshold_{_threshold_theta():.2f}", "#8172b3"),
            (
                "Bayesian",
                {"L0": f"{prefix}_bayesian_known", "L1": f"{prefix}_bayesian_b1"}.get(
                    level, f"{prefix}_bayesian_b"
                ),
                "#ccb974",
            ),
            ("hindsight", f"{prefix}_hindsight", "#64b5cd"),
        ):
            rows = level_rows[level_rows["name"] == name]
            if rows.empty:
                continue
            labels.append(label)
            values.append(float(rows.iloc[0]["losing_episode_share"]))
            colors.append(color)
        ax.bar(labels, values, color=colors)
        ax.set_ylim(0, 1)
        ax.set_title(LABELS[level])
        ax.set_ylabel("share of losing episodes")
        ax.tick_params(axis="x", rotation=28)
    fig.suptitle("Risk: share of episodes with negative trading profit")
    fig.tight_layout()
    fig.savefig(OUT / "risk_2x2.png", dpi=160)
    fig.savefig(OUT / "risk_2x2.pdf")
    plt.close(fig)


def _tuning() -> None:
    path = TABLES / "tuning_summary.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if frame.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, levels, ylabel, title in (
        (
            axes[0],
            ("L0", "L1"),
            "best validation mean weekly profit",
            "L0 / L1",
        ),
        (
            axes[1],
            ("L2_4", "L2_12"),
            "best validation mean terminal wealth",
            "L2 horizons",
        ),
    ):
        subset = frame[frame["level"].isin(levels)]
        labels = [
            f"{row['level']} {row['algorithm'].replace('_', ' ')}"
            for _, row in subset.iterrows()
        ]
        ax.bar(labels, subset["best_value"], color="#4c72b0")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Optuna search: best validation value per algorithm and level")
    fig.tight_layout()
    fig.savefig(OUT / "tuning_best_values.png", dpi=160)
    fig.savefig(OUT / "tuning_best_values.pdf")
    plt.close(fig)
    # Copy a representative importance plot.
    importance = REPO / "results" / "tuning" / "L1" / "ppo" / "parameter_importance.png"
    if importance.exists():
        shutil.copy2(importance, OUT / "tuning_importance_L1_ppo.png")


def _copy_existing() -> None:
    mappings = {
        REPO / "results" / "bayes_validation" / "calibration_curves.png": OUT / "bayesian_calibration.png",
        REPO / "results" / "bayes_validation" / "abc_comparison.png": OUT / "bayesian_abc.png",
        REPO / "results" / "bayes_kappa" / "kappa_sweep.png": OUT / "bayesian_kappa.png",
        REPO / "results" / "threshold_sweep" / "threshold_sweep.png": OUT / "threshold_sweep.png",
        FINAL / "figures" / "l1_ablations.png": OUT / "l1_ablations.png",
        FINAL / "figures" / "l1_paired_effects.png": OUT / "l1_paired_effects.png",
        FINAL / "figures" / "l2_4w_paired_effects.png": OUT / "l2_4w_paired_effects.png",
    }
    for source, target in mappings.items():
        if source.exists():
            shutil.copy2(source, target)


def main() -> int:
    _style()
    _test_primary()
    _curves()
    _risk()
    _tuning()
    _copy_existing()
    print(f"figures written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
