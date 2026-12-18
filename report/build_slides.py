"""Build the 15-minute presentation deck from the saved result artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "results" / "final"
FIGURES = Path(__file__).resolve().parent / "figures"
V2_TABLES = REPO / "archive" / "v2" / "final" / "tables"
OUT = Path(__file__).resolve().parent / "slides.pptx"

LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
PRIMARY = {
    "L0": "mean_weekly_trading_profit",
    "L1": "mean_weekly_trading_profit",
    "L2_4": "mean_terminal_wealth",
    "L2_12": "mean_terminal_wealth",
}
PREFIX = {"L0": "l0", "L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _load_data() -> dict[str, Any]:
    tables = FINAL / "tables"
    return {
        "per_policy": pd.read_csv(tables / "per_policy.csv"),
        "across": _load_json(tables / "across_seeds.json"),
        "paired": pd.read_csv(tables / "paired_comparisons.csv"),
        "learning": pd.read_csv(tables / "learning_efficiency_summary.csv"),
        "tuning": pd.read_csv(tables / "tuning_summary.csv"),
        "ordering": _load_json(tables / "ordering_check.json"),
        "calibration": _load_json(
            REPO / "results" / "bayes_validation" / "calibration_summary.json"
        ),
        "abc": _load_json(
            REPO / "results" / "bayes_validation" / "abc_validation.json"
        ),
        "threshold": _load_json(
            REPO / "results" / "threshold_sweep" / "summary.json"
        ),
        "v2_across": _load_json(V2_TABLES / "across_seeds.json"),
        "v2_ordering": _load_json(V2_TABLES / "ordering_check.json"),
        "gate2": _load_json(tables / "gate2_checks.json"),
    }


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)) and value != value:
        return "nan"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"
    return str(value)


def _bayes_mean(level: str, data: dict[str, Any]) -> float:
    per_policy = data["per_policy"]
    suffix = {"L0": "bayesian_known", "L1": "bayesian_b1"}.get(level, "bayesian_b")
    name = f"{PREFIX[level]}_{suffix}"
    rows = per_policy[
        (per_policy["level"] == level) & (per_policy["name"] == name)
    ]
    return float(rows.iloc[0][PRIMARY[level]]) if not rows.empty else float("nan")


def _best_rl(level: str, data: dict[str, Any]) -> tuple[str, float]:
    algorithms = data.get("across", {}).get(level, {})
    if not algorithms:
        return "—", float("nan")
    best = max(algorithms, key=lambda name: algorithms[name]["mean"])
    return best, float(algorithms[best]["mean"])


def _paired_sign(row: pd.Series) -> str:
    if float(row["ci95_lo"]) > 0:
        return "above"
    if float(row["ci95_hi"]) < 0:
        return "below"
    return "includes zero"


def _equal_weight_signs(
    data: dict[str, Any], level: str, reference: str
) -> list[str]:
    paired = data["paired"]
    prefix = PREFIX[level]
    signs = []
    for algorithm in ALGORITHMS:
        policy = f"{prefix}_{algorithm}_equal_weight"
        rows = paired[
            (paired["level"] == level)
            & (paired["kind"] == "equal_weight")
            & (paired["policy"] == policy)
            & (paired["reference"] == reference)
        ]
        signs.append(_paired_sign(rows.iloc[0]) if not rows.empty else "—")
    return signs


def _sign_phrase(signs: list[str]) -> str:
    if all(sign == "above" for sign in signs):
        return "all above"
    if all(sign == "below" for sign in signs):
        return "all below"
    if all(sign == "includes zero" for sign in signs):
        return "all include zero"
    labels = ("DQN", "PPO", "Recurrent")
    return ", ".join(
        f"{label} {sign}" for label, sign in zip(labels, signs, strict=True)
    )


def _new_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _title(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.75))
    frame = box.text_frame
    frame.clear()
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Arial"
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)


def _bullets(
    slide,
    items: list[str],
    *,
    left: float = 0.55,
    top: float = 1.25,
    width: float = 12.2,
    height: float = 5.8,
    font_size: int = 20,
) -> None:
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = box.text_frame
    frame.word_wrap = True
    frame.clear()
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.level = 0
        paragraph.space_after = Pt(8)
        run = paragraph.add_run()
        run.text = "• " + item
        run.font.name = "Arial"
        run.font.size = Pt(font_size)


def _image(slide, path: Path, *, left: float, top: float, width: float) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing slide figure: {path}")
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _title_slide(prs: Presentation) -> None:
    slide = _new_slide(prs)
    box = slide.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(1.0))
    frame = box.text_frame
    frame.clear()
    run = frame.paragraphs[0].add_run()
    run.text = "Turnip Market RL"
    run.font.name = "Arial"
    run.font.size = Pt(44)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
    box = slide.shapes.add_textbox(Inches(0.9), Inches(3.0), Inches(11.5), Inches(0.7))
    frame = box.text_frame
    frame.clear()
    run = frame.paragraphs[0].add_run()
    run.text = "Learning to buy and sell under a hidden price pattern"
    run.font.name = "Arial"
    run.font.size = Pt(24)
    box = slide.shapes.add_textbox(Inches(0.9), Inches(4.3), Inches(11.5), Inches(1.6))
    frame = box.text_frame
    frame.clear()
    for index, line in enumerate(
        [
            "Introduction to Reinforcement Learning (2143704) · Final project",
            "Dalit V · December 2026",
        ]
    ):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        run = paragraph.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(18)


def _static_slides(prs: Presentation, data: dict[str, Any]) -> None:
    labels = {"L0": "L0", "L1": "L1", "L2_4": "L2 4w", "L2_12": "L2 12w"}
    held_bullets = []
    for level in LEVELS:
        algorithm, mean = _best_rl(level, data)
        bayes = _bayes_mean(level, data)
        ratio = 100.0 * mean / bayes if bayes else float("nan")
        held_bullets.append(
            f"{labels[level]}: best {algorithm.replace('_', ' ')} "
            f"{_fmt(mean)} ({_fmt(ratio, 1)}% of Bayesian)."
        )
    paired_bullets = []
    for level in LEVELS:
        threshold = _sign_phrase(_equal_weight_signs(data, level, "threshold"))
        bayesian = _sign_phrase(_equal_weight_signs(data, level, "bayesian"))
        paired_bullets.append(
            f"{labels[level]}: vs threshold {threshold}; vs Bayesian {bayesian}."
        )
    learning = data.get("learning")
    if learning is not None and not learning.empty:
        total = int(learning["n_seeds"].sum())
        final = int(learning["seeds_reaching_95pct_final"].sum())
        bayes = int(learning["seeds_reaching_95pct_bayesian"].sum())
        reached_levels = sorted(
            set(learning.loc[learning["seeds_reaching_95pct_bayesian"] > 0, "level"])
        )
        learning_bullets = [
            f"{final}/{total} seed-level curves reached 95% of their own final value.",
            f"{bayes}/{total} reached 95% of the Bayesian validation value "
            f"(only on {', '.join(reached_levels)}).",
        ]
    else:
        learning_bullets = ["Learning curves are saved in the result tables."]
    paired = data["paired"]
    ablation_bullets = []
    for _, row in paired[paired["kind"] == "ablation_equal_weight"].iterrows():
        name = (
            str(row["policy"])
            .replace("l1_abl_", "")
            .replace("_equal_weight", "")
            .replace("_", "+")
        )
        ablation_bullets.append(
            f"{name}: {_fmt(row['mean_diff'])} "
            f"[{_fmt(row['ci95_lo'])}, {_fmt(row['ci95_hi'])}]."
        )
    ablation_bullets.append(
        "The Bayesian posterior helps PPO more than the price history does, "
        "but does not replace the history for DQN."
    )
    memory_rows = paired[paired["kind"] == "memory_equal_weight"]
    memory_text = ", ".join(
        f"{row['level']} {_fmt(row['mean_diff'])}"
        for _, row in memory_rows.iterrows()
    )
    memory_bullet = "Recurrent PPO - memoryless PPO (equal-weight): " + memory_text + "."
    across = data.get("across") or {}
    purchase_parts = []
    for level in LEVELS:
        for algorithm, values in across.get(level, {}).items():
            purchase_parts.append(
                f"{level} {algorithm.replace('_', ' ')} "
                f"{values['seeds_that_purchase']}/5"
            )
    all_buy = all(
        values["seeds_that_purchase"] == 5
        for level in LEVELS
        for values in across.get(level, {}).values()
    )
    purchase_bullet = (
        "Every seed of every agent buys, but results differ a lot between seeds "
        "(e.g. L0 PPO has one seed far below the other four)."
        if all_buy
        else "Purchase seeds: " + "; ".join(purchase_parts) + "."
    )
    tuning_bullet = (
        "Tuning: 50 trials per study, then the top 3 trials retrained on 3 more seeds; "
        "training is still unstable for some seeds."
    )
    memory_levels = {
        row["level"]: row for _, row in memory_rows.iterrows()
    }
    l1_memory = memory_levels.get("L1")
    recurrent_bullet = (
        "Recurrent PPO does NOT beat memoryless PPO on L1 "
        f"({_fmt(l1_memory['mean_diff'], 0)} [{_fmt(l1_memory['ci95_lo'], 0)}, "
        f"{_fmt(l1_memory['ci95_hi'], 0)}]); it is ahead on L0 and both L2 horizons."
        if l1_memory is not None
        else "Recurrent PPO vs PPO: see the paired table."
    )
    old_across = data.get("v2_across") or {}
    old_ordering = data.get("v2_ordering") or {}
    version_bullet = "Version 2 comparison unavailable."
    if old_across and old_ordering:
        old = old_across["L1"]["ppo_recurrent"]["mean"] / old_ordering["L1"]["bayesian"]
        new = across["L1"]["ppo_recurrent"]["mean"] / _bayes_mean("L1", data)
        version_bullet = (
            f"Recurrent PPO on L1: {100 * old:.0f}% -> {100 * new:.0f}% of the Bayesian "
            "policy (version 2 -> 3, different test weeks); other cells move by a few points."
        )
    l2_12_best, l2_12_mean = _best_rl("L2_12", data)
    l2_12_bayes = _bayes_mean("L2_12", data)
    l2_best_bullet = (
        f"L2 12w: best RL {l2_12_best.replace('_', ' ')} {_fmt(l2_12_mean)} "
        f"vs Bayesian {_fmt(l2_12_bayes)}."
    )
    slide = _new_slide(prs)
    _title(slide, "The problem")
    _bullets(
        slide,
        [
            "Sunday: buy turnips at a random base price (90–110).",
            "Monday–Saturday: twelve selling slots; unsold turnips spoil.",
            "A hidden pattern (four types) drives the week; the next week follows a transition matrix.",
            "RL agents see only public prices. A Bayesian baseline knows the generator.",
            "Question: how well can learning recover the value of the hidden rules?",
        ],
    )

    slide = _new_slide(prs)
    _title(slide, "Simulator and model")
    _bullets(
        slide,
        [
            "Reverse-engineered generator: fluctuating, large spike, decreasing, small spike.",
            "Exact integer price ceiling and the decoded transition matrix.",
            "Gate 1 reference check passed every comparison on 200,000 weeks.",
            "Levels: L0 (pattern known), L1 (one hidden week), L2 (4 or 12 weeks with wealth carry-over).",
        ],
        font_size=21,
    )

    slide = _new_slide(prs)
    _title(slide, "Problem formulation")
    _bullets(
        slide,
        [
            "Action: Discrete(5), fraction a/4; buy on Sunday or sell part of inventory.",
            "Reward: change in bells / B0, B0 = 100,000; terminal objective is profit or wealth.",
            "Observation: phase, price ratio, base, inventory, cash; history or belief variants.",
            "No action masking: every action is legal; spoilage is the cost of waiting.",
        ],
    )

    slide = _new_slide(prs)
    _title(slide, "Agents and references")
    _bullets(
        slide,
        [
            "Double DQN: online network picks the next action, target network evaluates it.",
            "Memoryless PPO and Recurrent PPO (LSTM size and critic-LSTM switch tuned).",
            "References: random, fixed sale slots, threshold rule, Bayesian heuristic, privileged hindsight.",
            "All levels use a two-stage curriculum: selling-only, then unrestricted.",
        ],
        font_size=20,
    )

    # Bayesian validation: calibration, then ABC on its own slide.
    slide = _new_slide(prs)
    _title(slide, "Bayesian filter: calibration")
    calibration = data.get("calibration") or {}
    abc = data.get("abc") or {}
    _bullets(
        slide,
        [
            "Filter over 4 patterns and 72 discrete configurations.",
            "Calibration: 20,000 simulated weeks, every price prefix.",
            f"Max calibration error: {_fmt(calibration.get('max_expected_calibration_error'), 4)}.",
            "Reliability diagrams compare predicted and empirical pattern frequencies in ten bins.",
            "B1 kappa selected per level on validation from 0.70 to 1.10 (1.0 on every level).",
        ],
        left=0.55,
        top=1.15,
        width=4.1,
        height=5.8,
        font_size=16,
    )
    _image(slide, FIGURES / "bayesian_calibration.png", left=4.7, top=1.15, width=6.0)

    slide = _new_slide(prs)
    _title(slide, "ABC rejection check")
    _image(slide, FIGURES / "bayesian_abc.png", left=0.9, top=1.25, width=11.5)
    _bullets(
        slide,
        [
            "Synthetic price paths: base 100, condition on the first two selling prices, keep 100k base-matched simulations.",
            f"Five observed-prefix cases; max |filter - ABC| = {_fmt(abc.get('max_abs_difference'), 4)}, "
            f"max z = {_fmt(abc.get('max_z'), 2)}.",
            "The exact filter posterior agrees with rejection ABC within Monte Carlo error.",
        ],
        left=0.9,
        top=4.25,
        width=11.5,
        height=2.7,
        font_size=18,
    )

    slide = _new_slide(prs)
    _title(slide, "Optuna tuning")
    tuning = data.get("tuning")
    completed_text = ""
    if tuning is not None and not tuning.empty:
        completed_text = (
            f"All 12 studies completed {int(tuning['n_trials_completed'].min())} trials "
            "(single seed, shortened budget)."
        )
    _bullets(
        slide,
        [
            "12 studies: 3 algorithms × 4 levels; 50 TPE trials each.",
            "One warm-start trial from a fixed manual configuration.",
            "Trial budgets: 100k steps (DQN/PPO), 20k (Recurrent PPO L0/L1), 50k (Recurrent PPO L2).",
            completed_text,
            "Next: pick the final configuration by selection, not by the best single trial.",
        ],
        left=0.55,
        top=1.15,
        width=5.0,
        height=5.6,
        font_size=17,
    )
    _image(slide, FIGURES / "tuning_best_values.png", left=5.6, top=1.15, width=7.2)

    slide = _new_slide(prs)
    _title(slide, "Configuration selection and protocol history")
    _bullets(
        slide,
        [
            "One-seed, short tuning trials are a noisy guide: top 3 trials per study retrained at full budget on seeds 47–49 (108 runs), scored on validation.",
            "The selected trial differs from the study's best trial in 8 of 12 studies.",
            "Version 1 -> 2: curriculum on all levels, 50 trials per study, belief feature fixed, known-pattern Bayesian on L0.",
            "Version 2 -> 3: multi-seed selection and new test weeks. These changes were prompted by version 2 test results.",
            version_bullet,
            "Selection uses validation only and the version 3 test weeks are new, but the project is not a pre-registered experiment.",
        ],
        font_size=17,
    )

    slide = _new_slide(prs)
    _title(slide, "Evaluation protocol")
    _bullets(
        slide,
        [
            "Five training seeds per algorithm and level; no seed removed.",
            "Full held-out test on new weeks (split 7301, unused before): 10,000 L1 weeks and 2,000 episodes per L2 horizon.",
            "Same episodes for all agents (common random numbers).",
            "Paired bootstrap: 2,000 resamples, seed 9001; scenario uncertainty for fixed policies.",
            "Metrics: mean, SD, losing share, CVaR 5%, purchase frequency, ROI, ratios to Bayesian and hindsight.",
        ],
        font_size=19,
    )

    slide = _new_slide(prs)
    _title(slide, "Held-out test results")
    _image(slide, FIGURES / "test_primary_2x2.png", left=0.5, top=1.15, width=8.2)
    _bullets(
        slide,
        held_bullets
        + [
            "RL bars: mean across five seeds; error bars: SD across seeds.",
            "References: threshold, Bayesian, hindsight, random, best fixed.",
        ],
        left=8.9,
        top=1.4,
        width=4.0,
        height=5.2,
        font_size=13,
    )

    slide = _new_slide(prs)
    _title(slide, "Paired comparisons (equal-weight RL vs references)")
    _bullets(
        slide,
        paired_bullets
        + [
            memory_bullet,
            "Positive paired differences favor the RL policy; intervals are 95% bootstrap CIs.",
        ],
        font_size=19,
    )

    slide = _new_slide(prs)
    _title(slide, "Learning curves and efficiency")
    _image(slide, FIGURES / "learning_curves_2x2.png", left=0.5, top=1.15, width=8.2)
    _bullets(
        slide,
        learning_bullets
        + [
            "Learning efficiency is the first step reaching 95% of final or Bayesian validation value.",
            "Shaded bands: ±1 sample SD across seeds.",
        ],
        left=8.9,
        top=1.5,
        width=4.0,
        height=5.0,
        font_size=14,
    )

    slide = _new_slide(prs)
    _title(slide, "Observation ablations on L1")
    _image(slide, FIGURES / "l1_ablations.png", left=0.5, top=1.15, width=8.4)
    _bullets(
        slide,
        ablation_bullets
        + ["Three seeds per ablation; 200k curriculum; paired 95% intervals."],
        left=9.1,
        top=1.5,
        width=3.8,
        height=5.0,
        font_size=13,
    )

    slide = _new_slide(prs)
    _title(slide, "Discussion and limitations")
    _bullets(
        slide,
        [
            "RL beats the threshold rule almost everywhere, but all agents stay far below the Bayesian policy on L2.",
            recurrent_bullet,
            purchase_bullet,
            tuning_bullet,
            "Five seeds and scenario-level intervals; the simulator is a stationary model and L2 observations use log-scaled resources.",
        ],
        font_size=17,
    )

    slide = _new_slide(prs)
    _title(slide, "Conclusion")
    _bullets(
        slide,
        [
            "A validated simulator and a complete, reproducible RL benchmark.",
            "Double DQN, PPO and Recurrent PPO compared with rule-aware and privileged references.",
            l2_best_bullet,
            "Optuna tuning with multi-seed selection, five seeds, new full-size tests, paired inference, ablations and Bayesian validation.",
            "Ablations: the Bayesian posterior helps PPO most, which points to inference about the hidden pattern as the missing piece.",
            "The gap between learning and knowing the rules is the central finding.",
        ],
        font_size=18,
    )

    slide = _new_slide(prs)
    _title(slide, "Sources and reproducibility")
    _bullets(
        slide,
        [
            "Treeki, TurnipPrices::calculate() gist; Ninji reverse engineering; mcpower pattern documentation.",
            "Sutton & Barto, Reinforcement Learning: An Introduction.",
            "Repository artifacts: results/final (tables, figures, manifest), results/tuning, results/selection, results/train (models), tag v3-results.",
            "All tables, figures and configuration manifests are saved in the repository.",
        ],
        font_size=18,
    )


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    if not (FINAL / "tables" / "per_policy.csv").exists():
        raise FileNotFoundError("missing final result tables; run the pipeline first")
    data = _load_data()
    _title_slide(prs)
    _static_slides(prs, data)
    prs.save(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
