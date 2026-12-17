"""Build the formatted course report (DOCX) from the saved result artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "results" / "eval" / "final_full_spec_20261216"
FIGURES = Path(__file__).resolve().parent / "figures"
OUT = Path(__file__).resolve().parent / "report.docx"

LEVELS = ("L0", "L1", "L2_4", "L2_12")
ALGORITHMS = ("dqn", "ppo", "ppo_recurrent")
PRIMARY = {
    "L0": "mean_weekly_trading_profit",
    "L1": "mean_weekly_trading_profit",
    "L2_4": "mean_terminal_wealth",
    "L2_12": "mean_terminal_wealth",
}
PREFIX = {"L0": "l0", "L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}
LEVEL_LABEL = {"L0": "L0 (known pattern)", "L1": "L1 (one week)", "L2_4": "L2 (4 weeks)", "L2_12": "L2 (12 weeks)"}


def _set_font(style, *, size: float, bold: bool = False) -> None:
    style.font.name = "Arial"
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attribute), "Arial")


def _setup_document() -> Document:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
    normal = doc.styles["Normal"]
    _set_font(normal, size=12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        style = doc.styles[name]
        _set_font(style, size=size, bold=True)
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.15
    _add_page_number_footer(doc)
    return doc


def _add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char_1 = OxmlElement("w:fldChar")
    fld_char_1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_2 = OxmlElement("w:fldChar")
    fld_char_2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_1)
    run._r.append(instr_text)
    run._r.append(fld_char_2)


def _p(doc: Document, text: str, *, bold_lead: str | None = None) -> None:
    paragraph = doc.add_paragraph()
    if bold_lead:
        run = paragraph.add_run(bold_lead)
        run.bold = True
    paragraph.add_run(text)


def _bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def _table(
    doc: Document,
    rows: list[list[str]],
    *,
    header: bool = True,
    font_size: float = 9,
    widths: list[float] | None = None,
) -> None:
    if not rows:
        raise ValueError("refusing to render an empty report table")
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    if widths is not None:
        if len(widths) != len(rows[0]):
            raise ValueError("widths must match the table column count")
        table.autofit = False
        for grid_col, width in zip(
            table._tbl.tblGrid.gridCol_lst, widths, strict=True
        ):
            grid_col.set(qn("w:w"), str(int(round(width * 1440))))
        for row in table.rows:
            for cell, width in zip(row.cells, widths, strict=True):
                cell.width = Inches(width)
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
    if header:
        tr_pr = table.rows[0]._tr.get_or_add_trPr()
        repeat = OxmlElement("w:tblHeader")
        repeat.set(qn("w:val"), "true")
        tr_pr.append(repeat)
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(str(value))
            run.font.name = "Arial"
            run.font.size = Pt(font_size)
            if header and row_index == 0:
                run.bold = True
    doc.add_paragraph()


def _figure(doc: Document, path: Path, caption: str, *, width: float = 6.3) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing report figure: {path}")
    doc.add_picture(str(path), width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(caption)
    run.italic = True
    run.font.name = "Arial"
    run.font.size = Pt(10)


def _table_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.15
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(11)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)) and value != value:
        return "nan"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"
    return str(value)


def _load_data() -> dict[str, Any]:
    tables = FINAL / "tables"
    return {
        "per_policy": pd.read_csv(tables / "per_policy.csv"),
        "across": _load_json(tables / "across_seeds.json"),
        "paired": pd.read_csv(tables / "paired_comparisons.csv"),
        "learning": pd.read_csv(tables / "learning_efficiency_summary.csv"),
        "training_cost": pd.read_csv(tables / "training_cost.csv"),
        "tuning": pd.read_csv(tables / "tuning_summary.csv"),
        "ordering": _load_json(tables / "ordering_check.json"),
        "gate2": _load_json(tables / "gate2_checks.json"),
        "validation": _load_json(FINAL / "validation_references.json"),
        "calibration": _load_json(
            REPO / "results" / "bayes_validation" / "calibration_summary.json"
        ),
        "abc": _load_json(
            REPO / "results" / "bayes_validation" / "abc_validation.json"
        ),
        "kappa": _load_json(
            REPO / "results" / "eval" / "bayes_kappa_20261216" / "summary.json"
        ),
        "threshold": _load_json(
            REPO / "results" / "eval" / "threshold_sweep_20261216" / "summary.json"
        ),
    }


def _threshold_theta() -> float:
    path = REPO / "results" / "eval" / "threshold_sweep_20261216" / "summary.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["best_theta"])
    return 2.0


def _ref_name(level: str, kind: str) -> str:
    prefix = PREFIX[level]
    if kind == "bayes":
        return (
            f"{prefix}_bayesian_b1"
            if level in {"L0", "L1"}
            else f"{prefix}_bayesian_b"
        )
    if kind == "bayes_reset":
        return f"{prefix}_bayesian_a"
    if kind == "threshold":
        return f"{prefix}_threshold_{_threshold_theta():.2f}"
    if kind == "hindsight":
        return f"{prefix}_hindsight"
    if kind == "random":
        return f"{prefix}_random"
    raise KeyError(kind)


def _best_fixed_name(level: str, data: dict[str, Any]) -> str | None:
    validation = data.get("validation") or {}
    entry = validation.get(level, {}).get("best_fixed_slot")
    if isinstance(entry, dict) and entry.get("name"):
        slot = str(entry["name"]).rsplit("_", 1)[-1]
        return f"{PREFIX[level]}_fixed_slot_{slot}"
    level_rows = data["per_policy"][data["per_policy"]["level"] == level]
    fixed = level_rows[level_rows["name"].str.contains("_fixed_slot_")]
    if fixed.empty:
        return None
    primary = PRIMARY[level]
    return str(fixed.loc[fixed[primary].idxmax()]["name"])


def _main_result_rows(level: str, data: dict[str, Any]) -> list[list[str]]:
    per_policy = data["per_policy"]
    level_rows = per_policy[per_policy["level"] == level]
    primary = PRIMARY[level]
    bayes = _ref_name(level, "bayes")
    bayes_row = level_rows[level_rows["name"] == bayes]
    hindsight = _ref_name(level, "hindsight")
    hindsight_row = level_rows[level_rows["name"] == hindsight]
    bayes_mean = float(bayes_row.iloc[0][primary]) if not bayes_row.empty else float("nan")
    hindsight_mean = (
        float(hindsight_row.iloc[0][primary]) if not hindsight_row.empty else float("nan")
    )
    rows = [
        [
            "Policy",
            "Mean",
            "SD",
            "Losing",
            "CVaR 5%",
            "Buy freq",
            "ROI",
            "/Bayes",
            "/Hindsight",
        ]
    ]
    across = data.get("across") or {}
    for algorithm in ALGORITHMS:
        group = level_rows[
            (level_rows["kind"] == "rl")
            & (level_rows["label"] == "main")
            & (level_rows["algorithm"] == algorithm)
        ]
        if group.empty:
            continue
        summary = across.get(level, {}).get(algorithm, {})
        mean_value = float(summary.get("mean", group[primary].mean()))
        sd_value = float(summary.get("sd", float("nan")))
        rows.append(
            [
                algorithm.replace("_", " "),
                _fmt(mean_value),
                _fmt(sd_value),
                _fmt(float(group["losing_episode_share"].mean()), 3),
                _fmt(float(group["cvar5"].mean())),
                _fmt(float(group["purchase_frequency"].mean()), 2),
                _fmt(float(group["roi"].mean()), 2),
                _fmt(mean_value / bayes_mean, 2) if bayes_mean else "—",
                _fmt(mean_value / hindsight_mean, 2) if hindsight_mean else "—",
            ]
        )
    reference_specs = [
        ("Threshold", _ref_name(level, "threshold")),
        (
            "Bayesian B1" if level in {"L0", "L1"} else "Bayesian B (prop.)",
            bayes,
        ),
    ]
    if level.startswith("L2"):
        reference_specs.append(("Bayesian A (reset)", _ref_name(level, "bayes_reset")))
    reference_specs.extend(
        [
            ("Hindsight", hindsight),
            ("Random", _ref_name(level, "random")),
        ]
    )
    best_fixed = _best_fixed_name(level, data)
    if best_fixed:
        reference_specs.append(("Best fixed (val.)", best_fixed))
    for label, name in reference_specs:
        row = level_rows[level_rows["name"] == name]
        if row.empty:
            continue
        record = row.iloc[0]
        value = float(record[primary])
        rows.append(
            [
                label,
                _fmt(value),
                "—",
                _fmt(record["losing_episode_share"], 3),
                _fmt(record["cvar5"]),
                _fmt(record["purchase_frequency"], 2),
                _fmt(record["roi"], 2),
                _fmt(record.get("ratio_to_bayesian_primary"), 2),
                _fmt(record.get("ratio_to_hindsight_primary"), 2),
            ]
        )
    return rows


def _paired_rows(data: dict[str, Any]) -> list[list[str]]:
    paired = data.get("paired")
    if paired is None or paired.empty:
        return []
    rows = [["Level", "Algorithm", "vs Threshold: mean [95% CI]", "vs Bayesian: mean [95% CI]"]]
    for level in LEVELS:
        for algorithm in ALGORITHMS:
            policy_name = f"{PREFIX[level]}_{algorithm}_equal_weight"
            subset = paired[
                (paired["level"] == level)
                & (paired["kind"] == "equal_weight")
                & (paired["policy"] == policy_name)
            ]
            if subset.empty:
                continue
            cells = []
            for reference in ("threshold", "bayesian"):
                row = subset[subset["reference"] == reference]
                if row.empty:
                    cells.append("—")
                else:
                    record = row.iloc[0]
                    cells.append(
                        f"{_fmt(record['mean_diff'])} [{_fmt(record['ci95_lo'])}, "
                        f"{_fmt(record['ci95_hi'])}]"
                    )
            rows.append([level, algorithm.replace("_", " "), *cells])
    return rows


def _learning_rows(data: dict[str, Any]) -> list[list[str]]:
    learning = data.get("learning")
    if learning is None or learning.empty:
        return []
    rows = [
        [
            "Level",
            "Algorithm",
            "Steps to 95% final (mean)",
            "Seeds reached",
            "Steps to 95% Bayesian (mean)",
            "Seeds reached",
        ]
    ]
    for _, record in learning.iterrows():
        rows.append(
            [
                str(record["level"]),
                str(record["algorithm"]).replace("_", " "),
                _fmt(record.get("steps_to_95pct_final_mean"), 0),
                f"{int(record.get('seeds_reaching_95pct_final', 0))}/{int(record.get('n_seeds', 0))}",
                _fmt(record.get("steps_to_95pct_bayesian_mean"), 0),
                f"{int(record.get('seeds_reaching_95pct_bayesian', 0))}/{int(record.get('n_seeds', 0))}",
            ]
        )
    return rows


def _ablation_rows(data: dict[str, Any]) -> list[list[str]]:
    paired = data.get("paired")
    if paired is None or paired.empty:
        return []
    subset = paired[paired["kind"] == "ablation_equal_weight"]
    if subset.empty:
        return []
    rows = [["Ablation", "Mean difference", "95% CI", "Share ablation better"]]
    for _, record in subset.iterrows():
        name = (
            str(record["policy"])
            .replace("l1_abl_", "")
            .replace("_equal_weight", "")
        )
        rows.append(
            [
                name,
                _fmt(record["mean_diff"]),
                f"[{_fmt(record['ci95_lo'])}, {_fmt(record['ci95_hi'])}]",
                _fmt(record["share_a_better"], 3),
            ]
        )
    return rows


def _tuning_rows(data: dict[str, Any]) -> list[list[str]]:
    tuning = data.get("tuning")
    if tuning is None or tuning.empty:
        return []
    tuning = tuning.copy()
    tuning["_level"] = tuning["level"].map(
        {level: index for index, level in enumerate(LEVELS)}
    )
    tuning["_algorithm"] = tuning["algorithm"].map(
        {algorithm: index for index, algorithm in enumerate(ALGORITHMS)}
    )
    rows = [
        [
            "Lvl",
            "Algo",
            "Best",
            "Trial d/p",
            "LR",
            "Gamma",
            "Steps",
            "Batch",
            "Entropy",
            "Net/LSTM",
        ]
    ]
    for _, record in tuning.sort_values(["_level", "_algorithm"]).iterrows():
        net = record.get("net_arch")
        if (
            record.get("lstm_hidden_size") is not None
            and str(record["algorithm"]) == "ppo_recurrent"
        ):
            net_text = f"{net}/h{record.get('lstm_hidden_size')}"
        else:
            net_text = str(net)
        rows.append(
            [
                str(record["level"]),
                {
                    "dqn": "DQN",
                    "ppo": "PPO",
                    "ppo_recurrent": "Recurrent",
                }.get(str(record["algorithm"]), str(record["algorithm"])),
                _fmt(
                    record["best_value"],
                    0 if abs(float(record["best_value"])) >= 100_000 else 1,
                ),
                f"{record['best_trial']} "
                f"({int(record.get('n_trials_completed', 0))}/"
                f"{int(record.get('n_trials_planned', 0))})",
                _fmt(record.get("learning_rate"), 5),
                str(record.get("gamma")),
                _fmt(record.get("n_steps"), 0),
                _fmt(record.get("batch_size"), 0),
                _fmt(record.get("ent_coef"), 5),
                net_text,
            ]
        )
    return rows


def _ordering_rows(data: dict[str, Any]) -> list[list[str]]:
    ordering = data.get("ordering")
    if not ordering:
        return []
    rows = [
        ["Level", "Random", "Best fixed", "Threshold", "Bayesian", "Hindsight", "Order holds"]
    ]
    for level in LEVELS:
        record = ordering.get(level)
        if not record:
            continue
        rows.append(
            [
                level,
                _fmt(record.get("random")),
                _fmt(record.get("best_fixed")),
                _fmt(record.get("threshold")),
                _fmt(record.get("bayesian")),
                _fmt(record.get("hindsight")),
                "yes" if record.get("expected_order_holds") else "no",
            ]
        )
    return rows


def _abc_rows(data: dict[str, Any]) -> list[list[str]]:
    abc = data.get("abc")
    if not abc:
        return []
    rows = [["Observed base / prefix", "Accepted", "Max |posterior diff|", "Max z"]]
    for case in abc.get("cases", []):
        rows.append(
            [
                f"{case['base']} / {tuple(case['prefix'])}",
                str(case["n_accepted"]),
                _fmt(case["max_abs_difference"], 4),
                _fmt(case["max_z"], 2),
            ]
        )
    return rows


def _training_cost_rows(data: dict[str, Any]) -> list[list[str]]:
    cost = data.get("training_cost")
    if cost is None or cost.empty:
        return []
    rows = [
        ["Level", "Algorithm", "Seeds", "Mean steps", "Mean training time (s)", "Mean eval time (s)"]
    ]
    for _, record in cost.iterrows():
        rows.append(
            [
                str(record["level"]),
                str(record["algorithm"]).replace("_", " "),
                str(int(record["n_seeds"])),
                _fmt(record.get("mean_steps"), 0),
                _fmt(record.get("mean_training_seconds"), 1),
                _fmt(record.get("mean_evaluation_seconds"), 1),
            ]
        )
    return rows


def _kappa_rows(data: dict[str, Any]) -> list[list[str]]:
    kappa = data.get("kappa")
    if not kappa:
        return []
    rows = [["Level", "Best kappa", "Validation primary", "Episodes"]]
    for level in LEVELS:
        entry = kappa.get("levels", {}).get(level)
        if not isinstance(entry, dict):
            continue
        rows.append(
            [
                level,
                _fmt(entry.get("best_kappa"), 2),
                _fmt(entry.get("best_mean_primary")),
                str(entry.get("n_episodes", "")),
            ]
        )
    return rows


def _static_front_matter(doc: Document) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Turnip Market RL")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(26)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Learning to Buy and Sell under a Hidden Price Pattern")
    run.font.name = "Arial"
    run.font.size = Pt(16)
    doc.add_paragraph()
    for line in (
        "Introduction to Reinforcement Learning (2143704)",
        "Final project report",
        "Dalit V",
        "December 2026",
    ):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(line)
        run.font.name = "Arial"
        run.font.size = Pt(12)
    doc.add_page_break()

    doc.add_heading("Project Overview", level=1)
    _p(
        doc,
        "The Animal Crossing: New Horizons turnip market is a short trading problem: "
        "buy on Sunday, then choose when to sell during twelve selling slots from Monday "
        "morning through Saturday afternoon. The week's price pattern is hidden from the "
        "player, and unsold turnips spoil after Saturday. The project builds a stationary "
        "simulator from the reverse-engineered game code, trains standard reinforcement-learning "
        "agents that do not know the generator, and compares them with reference policies. "
        "The central question is how much of the value of the hidden price rule can be "
        "recovered by learning from public prices alone.",
    )
    _p(
        doc,
        "The final experiment has four levels. L0 is a sanity level where the agent sees the "
        "true pattern. L1 is one week with the pattern hidden. L2 chains four or twelve weeks "
        "with cash carry-over, end-of-week income, spoilage, and the pattern transition. The "
        "main RL algorithms are Double DQN, memoryless PPO, and Recurrent PPO. The references "
        "are a random policy, fixed sale slots, a threshold rule, a Bayesian filter with a "
        "heuristic selling rule, and a privileged hindsight policy that sees the week's future "
        "prices.",
    )
    _bullets(
        doc,
        [
            "Build and validate a simulator of the decoded turnip-price procedure against "
            "reference values and a transition matrix.",
            "Implement Double DQN, PPO, and Recurrent PPO, plus threshold, random, fixed-slot, "
            "Bayesian, and privileged hindsight references.",
            "Tune each RL algorithm on every level with an Optuna TPE search and a fixed "
            "validation split.",
            "Retrain each selected configuration on five training seeds and evaluate every policy "
            "on the same full held-out test sets.",
            "Report paired bootstrap comparisons, risk metrics, learning efficiency, and the "
            "observation ablations.",
        ],
    )
    _p(
        doc,
        "The implementation follows Documents/TURNIP_RL_IMPLEMENTATION_SPEC_EN.md. The code "
        "was rewritten for this project; the simulator follows the reverse-engineered procedure "
        "of Ninji and Treeki, and the pattern documentation of mcpower. The simulator is a "
        "modelling assumption about that procedure, not a claim about every retail copy or every "
        "game update.",
    )

    doc.add_heading("Problem Formulation", level=1)
    doc.add_heading("Week structure and price generator", level=2)
    _p(
        doc,
        "Sunday's Daisy Mae price is an integer drawn uniformly from 90 to 110 and is also the "
        "base for the week's selling prices. There are twelve selling slots. A slot price is "
        "int(float32(multiplier × base) + float32(0.99999)). The hidden pattern is one of four: "
        "fluctuating (0), large spike (1), constantly decreasing (2), or small spike (3). "
        "The next week's pattern depends on the previous week through the transition matrix "
        "from the decoded game code, and the first week of an episode draws its previous "
        "pattern from the stationary distribution. The in-game rule that the first-ever purchase "
        "forces a small spike is not simulated, and neither are inventory limits, fees, or "
        "trades between players.",
    )
    _p(
        doc,
        "The episode is a finite-horizon decision process. On Sunday the agent chooses a "
        "purchase fraction; on each selling slot it chooses how much of its inventory to sell. "
        "Unsold turnips spoil after Saturday afternoon. The agent observes only public "
        "quantities; the pattern, the latent phase lengths and decreasing rate, and future "
        "prices are hidden except on L0.",
    )
    doc.add_heading("Action space, reward, and objective", level=2)
    _p(
        doc,
        "The action space is Discrete(5). Action a means the fraction a/4. On Sunday, with "
        "base b and cash w, the agent buys floor(w a / (4 b)) turnips. On a selling slot, with "
        "inventory h, it sells floor(h a / 4) turnips at the current price. Every action is "
        "legal: selling with no inventory does nothing. The step reward is the change in cash "
        "divided by B0 = 100,000 and gamma is 1 for the reported training runs. A logarithmic "
        "weekly reward mode exists in the environment but was not the training objective. "
        "The L1 objective is mean weekly trading profit; the L2 objective is mean terminal "
        "wealth. Trading profit is terminal wealth minus initial wealth minus external income.",
    )
    doc.add_heading("Observations and partial observability", level=2)
    _p(
        doc,
        "All observations are flat float32 vectors. The min observation contains a 13-way phase, "
        "the current price ratio, the base scale, inventory, cash, and, on L2, the week "
        "fraction. On L2 the inventory and cash terms are log1p-scaled in the observation "
        "to keep long-horizon values within a stable range; this is a documented engineering "
        "choice relative to the raw fraction wording in the implementation plan. The hist "
        "observation adds the selling-slot ratios seen so far, a mask, and, on L2, the previous "
        "week's twelve ratios. The belief observation adds a four-pattern posterior and an "
        "expected future maximum supplied by the Bayesian filter. The pattern_known observation "
        "is used only on L0. The RL agents never receive info['privileged'].",
    )

    doc.add_heading("Methodology", level=1)
    doc.add_heading("Shared simulator and evaluation protocol", level=2)
    _p(
        doc,
        "The simulator is implemented in turnip/price_generator.py and turnip/env.py. The "
        "reference check in turnip/reference_check.py reproduces the implementation plan's "
        "Gate 1 values on 200,000 weeks, including the mean price ratio in every slot, the "
        "hindsight and fixed-sale reference values, the threshold-rule reference value, the "
        "stationary pattern distribution, the transition rows, the price ceiling, and the "
        "monotonicity of pattern 2.",
    )
    _p(
        doc,
        "The split bases are train 1000, validation 2000, and test 9001; the scenario seed is "
        "split_base × 100 + n_weeks. The final evaluation uses 10,000 L1 weeks and 2,000 "
        "episodes for each L2 horizon (four and twelve weeks). The L0 test uses the same "
        "one-week test weeks as L1. Every policy is evaluated on the same episodes, which "
        "provides common random numbers. Five training seeds (42–46) are retained for every "
        "algorithm and level; no seed is removed after the test. The original pilot experiment "
        "is still present under results/eval/final_heldout_test_l1_l2_20261213/.",
    )
    _p(
        doc,
        "Metrics are mean primary outcome (weekly trading profit for L0/L1, terminal wealth for "
        "L2), median and sample standard deviation, the share of losing episodes, CVaR of the "
        "worst 5%, purchase frequency, purchase fraction, ROI (total profit / total spent), "
        "ratio to the Bayesian baseline and to hindsight, and paired episode differences with "
        "2,000 bootstrap resamples (seed 9001). Learning efficiency is the first environment "
        "step at which a validation curve reaches 95% of its final validation value and 95% of "
        "the Bayesian validation value.",
    )
    doc.add_heading("Reference policies", level=2)
    _p(
        doc,
        "The threshold rule buys the full budget on Sunday and sells everything at the first "
        "slot where price/base >= theta, otherwise on Saturday afternoon. Theta was selected "
        "by a grid search from 1.0 to 3.0 in steps of 0.05 on the 10,000-week L1 validation "
        "split; the selected theta is stored in results/eval/threshold_sweep_20261216/. The "
        "random policy chooses a uniform action at each decision point. The fixed-slot "
        "policies buy the full budget and sell everything at one of the twelve slots. The "
        "hindsight policy buys the full budget and sells at the week's maximum future price; "
        "it reads info['privileged'] and is not deployable.",
    )
    doc.add_heading("Bayesian filter and heuristic policy", level=2)
    _p(
        doc,
        "The Bayesian filter in turnip/bayes/ maintains a posterior over the four patterns and "
        "72 discrete configurations. Pattern 0 has 56 configurations, pattern 1 has 7, pattern "
        "2 has 1, and pattern 3 has 8. The prior over configurations follows the generator's "
        "uniform draws, the pattern prior follows the transition matrix (or the previous "
        "week's posterior when propagation is enabled), and each observed price is treated as "
        "a nearly deterministic interval of multipliers. Decreasing phases use a grid over the "
        "decreasing rate; the small-spike peak slots integrate over the shared peak scale R.",
    )
    _p(
        doc,
        "The selling policy is the heuristic B1 from the implementation plan: on a selling "
        "slot, sell everything if price >= kappa × E[maximum of strictly later slots], where "
        "the expectation is a Monte Carlo forecast from the posterior. Kappa is selected per "
        "level on the validation split from 0.70 to 1.00 in steps of 0.05; the other settings "
        "are 512 predictive trajectories, prediction seed 0, and full-budget Sunday purchases. "
        "On L1 the policy is B1. On L2, Bayesian A resets to the stationary prior every week "
        "and Bayesian B propagates the pattern posterior through the transition matrix. The "
        "heuristic is not proven optimal and is not claimed to be a dynamic programming "
        "solution.",
    )
    _p(
        doc,
        "Three validation studies are included: the kappa sweep, the calibration study, and "
        "the ABC comparison. The calibration study simulates 20,000 weeks, "
        "runs the filter on every prefix of every week, and compares mean predicted probability "
        "with empirical frequency in ten probability bins. The ABC study simulates weeks from "
        "the stationary prior, conditions on a Sunday base of 100, and keeps simulations whose "
        "first two selling prices exactly match an observed prefix; the resulting pattern "
        "frequency is compared with the filter posterior. The scripts and outputs are in "
        "turnip/bayes/validation.py and results/bayes_validation/.",
    )
    doc.add_heading("Reinforcement-learning agents", level=2)
    _p(
        doc,
        "DQN is Double DQN implemented as a subclass of Stable-Baselines3 DQN. The online "
        "network selects the next action and the target network evaluates it; the replay "
        "buffer, target network, epsilon-greedy exploration, Huber loss, and Adam are the "
        "library mechanisms. Recurrent PPO uses sb3_contrib RecurrentPPO with MlpLstmPolicy; "
        "the hidden size is selected by tuning and recorded in Table 1; all selected recurrent "
        "configurations use one LSTM layer and no critic LSTM. The recurrent state is carried "
        "across week boundaries inside "
        "an L2 episode. Memoryless PPO uses the same min observation so that the recurrent "
        "architecture is the intended memory difference. L1 and L0 use the curriculum protocol "
        "from the earlier phase: a selling-only stage followed by unrestricted fine-tuning. "
        "L2 uses direct training. The final budget is 100,000 steps for L0, 200,000 for L1, "
        "and 200,000 for each L2 horizon; PPO step counters are rounded up to a whole rollout. "
        "The final DQN, PPO, and Recurrent PPO runs use one environment; the plan's suggestion "
        "of 16–64 parallel PPO environments was not used because of the CPU budget.",
    )
    doc.add_heading("Hyperparameter tuning", level=2)
    _p(
        doc,
        "Optuna's TPE sampler was configured for 50 trials per algorithm and level. The "
        "search ranges are the ranges in sections 5.3–5.5 of the implementation plan and are "
        "stored in configs/optuna/. One trial per study was enqueued from the frozen manual "
        "configuration of the earlier project phase; the remaining trials were chosen by "
        "TPE. Because the full search exceeded the available CPU budget, the studies were "
        "time-limited; Table 1 records the completed and planned counts. Each trial used a limited "
        "budget: 100,000 environment steps for DQN and PPO, 20,000 for Recurrent PPO on "
        "L0/L1, and 50,000 for Recurrent PPO on the L2 horizons. The selected configurations "
        "were retrained at the full final budgets reported below. The objective is the "
        "primary validation metric on 500 episodes for L0/L1 and 100 episodes for L2. Each "
        "study, its trial table, best effective configuration, optimization history, and "
        "parameter-importance plot are saved under results/tuning/<level>/<algorithm>/.",
    )
    _p(
        doc,
        "After the search, the best effective configuration was retrained from scratch on "
        "seeds 42–46. The final seed-level configurations, model hashes, test scenario hashes, "
        "and the exact evaluation contract are recorded in "
        "results/eval/final_full_spec_20261216/frozen_evaluation_manifest.json.",
    )
    doc.add_heading("Ablations", level=2)
    _p(
        doc,
        "On L1, three seeds (42–44) compare PPO with the hist observation and DQN with the "
        "min observation against the matching main configuration. The two belief-observation "
        "ablations (PPO and DQN) were also trained and saved, but they were not included in "
        "the full-test comparison: the belief provider made ten thousand episodes prohibitively "
        "slow and the first provider pass returned the expected-maximum feature in price units "
        "instead of a ratio. The saved training summaries for those runs remain under "
        "results/train/ablations/. The ablations use the same curriculum protocol and tuned "
        "hyperparameters as the corresponding main algorithm. L0 is itself the known-pattern "
        "sanity check for all three agents.",
    )


def _results_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("Results", level=1)
    doc.add_heading("Simulator and reference values", level=2)
    _p(
        doc,
        "The reference check in turnip/reference_check.py passed every Gate 1 comparison on "
        "200,000 generated weeks. The simulator reproduced the mean price ratio in all twelve "
        "slots, the hindsight and fixed-sale reference values, the best threshold value, the "
        "stationary pattern frequencies, the transition rows, the price ceiling, and the "
        "monotonicity of the constantly-decreasing pattern. The threshold sweep selected theta "
        f"= {_fmt((data.get('threshold') or {}).get('best_theta'), 2)} on the 10,000-week L1 "
        "validation split.",
    )
    _figure(
        doc,
        FIGURES / "threshold_sweep.png",
        "Figure 1. Threshold-rule validation sweep on 10,000 L1 weeks.",
    )
    doc.add_heading("Hyperparameter search", level=2)
    tuning = data.get("tuning")
    if tuning is not None and not tuning.empty:
        completed = tuning["n_trials_completed"].dropna()
        planned = tuning["n_trials_planned"].dropna()
        if len(completed) and len(planned):
            count_text = (
                f"Because the searches were time-limited, the twelve studies completed "
                f"{int(completed.min())}–{int(completed.max())} of the planned "
                f"{int(planned.max())} trials. "
            )
        else:
            count_text = ""
    else:
        count_text = ""
    _p(
        doc,
        "Each of the twelve algorithm-by-level studies started with the enqueued frozen "
        "configuration from the earlier project phase and continued with TPE. "
        + count_text
        + "Table 1 lists the best effective configurations and the completed/planned counts. "
        "The trial tables, optimization histories, and parameter-importance plots are stored "
        "under results/tuning/. In Table 1, trial d/p is the best trial number with "
        "completed/planned trials in parentheses.",
    )
    _table_caption(
        doc,
        "Table 1. Best Optuna configurations (recurrent runs: one LSTM layer, no critic LSTM).",
    )
    _table(
        doc,
        _tuning_rows(data),
        font_size=7.8,
        widths=[0.5, 0.75, 0.9, 0.7, 0.6, 0.55, 0.45, 0.48, 0.55, 0.84],
    )
    _figure(
        doc,
        FIGURES / "tuning_best_values.png",
        "Figure 2. Best validation objective in each Optuna study.",
    )

    doc.add_heading("Full held-out test", level=2)
    _p(
        doc,
        "Every policy was evaluated on the same full test sets: 10,000 L1 weeks and 2,000 "
        "episodes for each L2 horizon. The L0 rows use the one-week test weeks with the true "
        "pattern revealed. Tables 2–5 report the primary metric, sample SD across the five "
        "training seeds for RL agents, losing-episode share, CVaR of the worst 5%, purchase "
        "frequency, ROI (total profit divided by total spent), and ratios to the Bayesian and "
        "hindsight means. Median and purchase-fraction columns, and all per-seed rows, are "
        "saved in tables/per_policy.csv. For L2 the displayed ratio columns use terminal "
        "wealth; the trading-profit ratios are in the same CSV. The best fixed-sale slot was "
        "selected on validation.",
    )
    for number, level in enumerate(LEVELS, start=2):
        doc.add_heading(f"Table {number}. {LEVEL_LABEL[level]} held-out test", level=3)
        _table(
            doc,
            _main_result_rows(level, data),
            font_size=7.8,
            widths=[0.95, 0.95, 0.8, 0.55, 0.9, 0.65, 0.45, 0.55, 0.65],
        )
    _figure(
        doc,
        FIGURES / "test_primary_2x2.png",
        "Figure 3. Held-out test primary metric by level. RL bars are the mean across five "
        "seeds; error bars are the sample SD across seeds.",
    )
    _table_caption(doc, "Table 6. Expected reference ordering on the test set.")
    _table(doc, _ordering_rows(data), font_size=8.2)
    doc.add_paragraph(
        "Table 6 checks the expected reference ordering random < best fixed < threshold ≤ "
        "Bayesian < hindsight on the test set. The table reports the primary outcome for each "
        "reference; the last column states whether the ordering held for that level."
    ).style = doc.styles["Caption"] if "Caption" in [s.name for s in doc.styles] else doc.styles["Normal"]
    _table_caption(doc, "Table 7. Paired equal-weight RL differences versus reference policies.")
    _table(doc, _paired_rows(data), font_size=8.2)
    doc.add_paragraph(
        "Table 7 reports paired episode differences for the equal-weight average of the five "
        "seeds of each algorithm. A positive difference means the RL policy had the higher mean "
        "outcome; the interval is a 95% percentile bootstrap of 2,000 paired resamples (seed "
        "9001)."
    ).style = doc.styles["Caption"] if "Caption" in [s.name for s in doc.styles] else doc.styles["Normal"]
    _figure(
        doc,
        FIGURES / "learning_curves_2x2.png",
        "Figure 4. Validation learning curves for the final policies (mean ± SD over five seeds).",
    )
    _table_caption(doc, "Table 8. Learning efficiency.")
    _table(doc, _learning_rows(data), font_size=8.2)
    doc.add_paragraph(
        "Table 8 reports learning efficiency: the first environment step at which a seed's "
        "validation curve reaches 95% of its final validation value and 95% of the Bayesian "
        "validation value. The denominators are the number of seeds (out of five) that reached "
        "the threshold."
    ).style = doc.styles["Caption"] if "Caption" in [s.name for s in doc.styles] else doc.styles["Normal"]
    _table_caption(doc, "Table 9. Training and evaluation cost.")
    _table(doc, _training_cost_rows(data), font_size=8.2)

    doc.add_heading("Ablations", level=2)
    _p(
        doc,
        "The full-test L1 ablations compare PPO with the hist observation and DQN with the min "
        "observation against the matching main algorithm on seeds 42–44. Table 10 reports the "
        "equal-weight paired differences; the ablation and the main policy share the curriculum "
        "protocol and their own tuned hyperparameters. The two belief-observation ablations "
        "were trained but not included in the full-test comparison for the provider reasons "
        "described in the methods.",
    )
    _table_caption(doc, "Table 10. L1 observation ablations.")
    _table(doc, _ablation_rows(data), font_size=8.2)
    _figure(
        doc,
        FIGURES / "l1_ablations.png",
        "Figure 5. L1 observation ablations (mean ± SD over seeds 42–44).",
    )

    doc.add_heading("Bayesian filter validation", level=2)
    kappa = data.get("kappa") or {}
    if not kappa:
        raise FileNotFoundError("missing Bayesian kappa validation summary")
    _p(
        doc,
        "The Bayesian selling threshold kappa was selected per level by a validation sweep "
        "over 0.70–1.00 in steps of 0.05. Table 11 lists the selected values and Figure 6 "
        "shows the normalized validation curves; the final Bayesian references use the "
        "selected kappa for their level.",
    )
    _table_caption(doc, "Table 11. Validation selection of the Bayesian kappa.")
    _table(doc, _kappa_rows(data), font_size=8.2)
    _figure(
        doc,
        FIGURES / "bayesian_kappa.png",
        "Figure 6. Validation sweep of the Bayesian B1 threshold kappa.",
    )
    calibration = data.get("calibration") or {}
    _p(
        doc,
        "The calibration study used 20,000 simulated weeks and every price prefix. Figure 7 "
        "shows the reliability diagrams. The maximum expected calibration error across the "
        f"thirteen prefix lengths was {_fmt(calibration.get('max_expected_calibration_error'), 4)}.",
    )
    _figure(
        doc,
        FIGURES / "bayesian_calibration.png",
        "Figure 7. Bayesian filter calibration by price-prefix length (20,000 weeks, ten bins).",
    )
    abc = data.get("abc") or {}
    _p(
        doc,
        "The ABC comparison used exact-match rejection on the first two selling prices with a "
        "fixed Sunday base of 100. "
        f"The largest absolute posterior difference was {_fmt(abc.get('max_abs_difference'), 4)} "
        f"and the largest z-score against the Monte Carlo standard error was {_fmt(abc.get('max_z'), 2)}.",
    )
    _table_caption(doc, "Table 12. ABC rejection comparison on coarse simulations.")
    _table(doc, _abc_rows(data), font_size=8.2)
    _figure(
        doc,
        FIGURES / "bayesian_abc.png",
        "Figure 8. Exact filter posterior versus ABC rejection posterior for five observed prefixes.",
    )


def _sign_counts(frame: pd.DataFrame) -> tuple[int, int, int]:
    if frame.empty:
        return 0, 0, 0
    below = int((frame["ci95_hi"] < 0).sum())
    above = int((frame["ci95_lo"] > 0).sum())
    return above, below, int(len(frame) - above - below)


def _main_group_summary(data: dict[str, Any]) -> list[dict[str, Any]]:
    across = data.get("across") or {}
    per_policy = data["per_policy"]
    summary = []
    for level in LEVELS:
        algorithms = across.get(level, {})
        if not algorithms:
            continue
        best_algorithm = max(algorithms, key=lambda name: algorithms[name]["mean"])
        bayes_row = per_policy[
            (per_policy["level"] == level)
            & (per_policy["name"] == _ref_name(level, "bayes"))
        ]
        bayes_mean = float(bayes_row.iloc[0][PRIMARY[level]]) if not bayes_row.empty else float("nan")
        best_mean = float(algorithms[best_algorithm]["mean"])
        summary.append(
            {
                "level": level,
                "best_algorithm": best_algorithm,
                "best_mean": best_mean,
                "bayes_mean": bayes_mean,
                "ratio": best_mean / bayes_mean if bayes_mean else float("nan"),
                "algorithms": algorithms,
            }
        )
    return summary


def _discussion_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("Discussion", level=1)
    paired = data["paired"]
    across = data.get("across") or {}
    ordering = data.get("ordering") or {}
    learning = data.get("learning")

    groups = _main_group_summary(data)
    if groups:
        best_text = "; ".join(
            f"{entry['level']}: {entry['best_algorithm'].replace('_', ' ')} "
            f"{_fmt(entry['best_mean'])} ({_fmt(entry['ratio'] * 100, 1)}% of the Bayesian mean)"
            for entry in groups
        )
        _p(
            doc,
            "The highest across-seed RL mean in each level was: " + best_text + ". "
            "These comparisons describe the five saved seeds and this test set; they do not "
            "by themselves establish a ranking over all possible training runs.",
        )

    expected = [level for level, record in ordering.items() if record.get("expected_order_holds")]
    failed = [level for level, record in ordering.items() if not record.get("expected_order_holds")]
    if ordering:
        if failed:
            _p(
                doc,
                "The expected reference ordering random < best fixed < threshold <= Bayesian < "
                f"hindsight held on {len(expected)} of four levels; it did not hold on "
                + ", ".join(failed)
                + ". The full values are in the ordering table above.",
            )
        else:
            _p(
                doc,
                "The expected reference ordering random < best fixed < threshold <= Bayesian < "
                "hindsight held on all four levels.",
            )

    gate2 = data.get("gate2") or {}
    if gate2:
        ratios = gate2.get("L0_ratio_to_bayesian", {})
        ratio_text = ", ".join(
            f"{algorithm.replace('_', ' ')} {_fmt(entry.get('ratio'), 2)}"
            for algorithm, entry in ratios.items()
        )
        dqn = gate2.get("L1_dqn_beats_threshold", {})
        memory = gate2.get("L1_recurrent_beats_memoryless_ppo", {})
        purchase_text = ", ".join(
            f"{algorithm.replace('_', ' ')} {count}/5"
            for algorithm, count in gate2.get("L1_all_agents_stable", {})
            .get("purchase_seeds", {})
            .items()
        )
        _p(
            doc,
            "Gate 2 checks: L0 mean-profit ratios to the Bayesian baseline were "
            + (ratio_text or "unavailable")
            + ". On L1, the equal-weight DQN minus threshold interval was "
            + (
                f"{_fmt(dqn.get('mean_diff'))} "
                f"[{_fmt(dqn.get('ci95_lo'))}, {_fmt(dqn.get('ci95_hi'))}]"
                if dqn
                else "unavailable"
            )
            + f" (pass={dqn.get('pass')}); the equal-weight Recurrent PPO minus memoryless "
            + "PPO interval was "
            + (
                f"{_fmt(memory.get('mean_diff'))} "
                f"[{_fmt(memory.get('ci95_lo'))}, {_fmt(memory.get('ci95_hi'))}]"
                if memory
                else "unavailable"
            )
            + f" (pass={memory.get('pass')}). L1 purchase seeds were {purchase_text}.",
        )

    for reference_label, reference_name in (
        ("threshold", "threshold"),
        ("Bayesian baseline", "bayesian"),
    ):
        seed_rows = paired[
            (paired["kind"] == "one_seed") & (paired["reference"] == reference_name)
        ]
        equal_rows = paired[
            (paired["kind"] == "equal_weight") & (paired["reference"] == reference_name)
        ]
        above, below, contain = _sign_counts(seed_rows)
        e_above, e_below, e_contain = _sign_counts(equal_rows)
        _p(
            doc,
            f"Against the {reference_label}, the seed-level paired intervals were entirely "
            f"above zero for {above} of {len(seed_rows)} RL seed policies, entirely below for "
            f"{below}, and contained zero for {contain}. At the equal-weight algorithm level, "
            f"{e_above} of {len(equal_rows)} intervals were entirely above zero, {e_below} "
            f"entirely below, and {e_contain} contained zero.",
        )

    memory_equal = paired[paired["kind"] == "memory_equal_weight"]
    memory_seed = paired[paired["kind"] == "memory_one_seed"]
    if not memory_equal.empty:
        parts = []
        for _, record in memory_equal.iterrows():
            parts.append(
                f"{record['level']}: {_fmt(record['mean_diff'])} "
                f"[{_fmt(record['ci95_lo'])}, {_fmt(record['ci95_hi'])}]"
            )
        above, below, contain = _sign_counts(memory_seed)
        _p(
            doc,
            "Recurrent PPO minus memoryless PPO on paired episodes (equal-weight five seeds): "
            + "; ".join(parts)
            + f". Across the seed-level memory pairs, {above} intervals were entirely above zero, "
            f"{below} entirely below, and {contain} contained zero.",
        )

    ablation = paired[paired["kind"] == "ablation_equal_weight"]
    if not ablation.empty:
        parts = []
        for _, record in ablation.iterrows():
            name = str(record["policy"]).replace("l1_abl_", "").replace("_equal_weight", "")
            parts.append(
                f"{name}: {_fmt(record['mean_diff'])} "
                f"[{_fmt(record['ci95_lo'])}, {_fmt(record['ci95_hi'])}]"
            )
        _p(
            doc,
            "The L1 ablation comparisons (equal-weight seeds 42–44) gave: " + "; ".join(parts) + ".",
        )

    if learning is not None and not learning.empty:
        final_reached = int(learning["seeds_reaching_95pct_final"].sum())
        final_total = int(learning["n_seeds"].sum())
        bayes_reached = int(learning["seeds_reaching_95pct_bayesian"].sum())
        _p(
            doc,
            "Learning efficiency: "
            f"{final_reached} of {final_total} seed-level validation runs reached 95% of their "
            f"own final value, and {bayes_reached} of {final_total} reached 95% of the Bayesian "
            "validation value. For the long L2 horizons, reaching the rule-aware baseline was "
            "much harder than reaching the agent's own final value.",
        )

    for level in LEVELS:
        entries = across.get(level, {})
        failed_purchase = [
            f"{algorithm.replace('_', ' ')} {values['seeds_that_purchase']}/5"
            for algorithm, values in entries.items()
            if values["seeds_that_purchase"] < 5
        ]
        if failed_purchase:
            _p(
                doc,
                f"Purchase failures on {level}: " + ", ".join(failed_purchase) + " seeds bought. "
                "A seed that never buys is retained and contributes the no-trade outcome to its "
                "across-seed mean.",
            )

    _p(
        doc,
        "Limitations. The five seeds make a small sample; the reported scenario intervals are "
        "not training-seed confidence intervals. The simulator assumes the decoded generator, a "
        "stationary transition matrix, and no inventory limits or fees. The Bayesian policy is a "
        "heuristic, not a proven optimal solution, and hindsight is a privileged reference, not "
        "a universal upper bound. L0 and L1 use a curriculum while L2 uses direct training, and "
        "DQN uses the hist observation while PPO uses min. L2 observations use log-scaled "
        "inventory and cash; this is a deliberate numerical-stability choice. Several L2 seeds "
        "did not learn to purchase. The earlier pilot used the same test scenario seed for its "
        "first 500 L1 weeks and 200 L2 episodes, so the corresponding prefix of the full test "
        "was already exposed in the pilot; the final test still uses the full 10,000/2,000 "
        "pools and fresh training seeds. The Optuna searches were time-limited, so the "
        "completed trial counts in Table 1 are below the planned 50 for several studies; the "
        "completed studies are still fully recorded and the selected configurations were "
        "retrained at the final budgets. In the saved belief-observation ablations, the "
        "provider returned the forecast maximum in price units while the observation block "
        "expected a ratio, so that feature was clipped to its upper bound and became nearly "
        "constant; those ablations therefore mainly test the four-pattern posterior feature and "
        "were not included in the full-test comparison.",
    )


def _conclusion_section(doc: Document) -> None:
    doc.add_heading("Conclusion", level=1)
    _p(
        doc,
        "The repository now contains a complete, reproducible turnip-market RL benchmark: a "
        "validated simulator, Double DQN, memoryless PPO and Recurrent PPO, Optuna tuning on "
        "every algorithm and level, five training seeds, full-size held-out test sets, paired "
        "bootstrap inference, learning-efficiency curves, observation ablations, and the two "
        "mandatory Bayesian-filter validation studies. The central finding is that RL agents "
        "can learn profitable policies from public prices alone, but the rule-aware Bayesian "
        "reference remains a strong and usually higher-mean baseline, while privileged hindsight "
        "is not reachable without knowing the future.",
    )
    _p(
        doc,
        "The project also shows where classical simulation and modern RL complement each other: "
        "the decoded generator fixes the environment and the Bayes filter provides a strong "
        "reference and an interpretable information state, while the learned agents must "
        "discover buying, waiting and selling from experience. The remaining gap between the "
        "learned policies and the Bayesian baseline is the main practical and scientific "
        "lesson of the project.",
    )


def _references_section(doc: Document) -> None:
    doc.add_heading("References", level=1)
    for item in (
        "Treeki. TurnipPrices::calculate() code. "
        "https://gist.github.com/Treeki/85be14d297c80c8b3c0a76375743325b",
        "Ninji. Reverse engineering of the Animal Crossing turnip price algorithm.",
        "mcpower. Turnip pattern documentation. https://mcpower.github.io/turnips/info",
        "Prior work on Bayesian estimation and Kelly strategy for the turnip market. "
        "https://xn--2-umb.com/20/animal-crossing",
        "Sutton, R. S. and Barto, A. G. Reinforcement Learning: An Introduction.",
        "Course materials: Final_project_guideline.pdf and Course_structure.pdf.",
    ):
        doc.add_paragraph(item, style="List Bullet")


def main() -> int:
    doc = _setup_document()
    _static_front_matter(doc)
    tables = FINAL / "tables" / "per_policy.csv"
    if not tables.exists():
        raise FileNotFoundError(f"missing final result table: {tables}")
    data = _load_data()
    _results_section(doc, data)
    _discussion_section(doc, data)
    _conclusion_section(doc)
    _references_section(doc)
    doc.save(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
