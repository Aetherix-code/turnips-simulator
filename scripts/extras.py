"""Course-inspired additions: fitted backward induction and DAgger imitation.

Two extra policies, evaluated on the same held-out test weeks as everything
else and written under ``results/extras/``:

* ``fitted_dp``: B1's filter with a learned continuation value in place of
  ``kappa * E[later maximum]`` (approximate dynamic programming).
* ``student_bc`` and ``student_dagger``: an MLP on the ``hist`` observation
  trained to copy the Bayesian policy, by plain behaviour cloning and by
  DAgger.

Settings that need choosing (the ridge strength, the DAgger round count) are
fixed in advance or chosen on validation episodes; the test split is only
scored once at the end. Results do not feed back into the frozen pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turnip import fitted_dp, imitation
from turnip.evaluate import (
    LEVELS,
    bayesian_kappa,
    build_eval_set,
    make_env,
    score_frame,
    write_policy_result,
)
from turnip.metrics import paired_episode_difference
from turnip.rollout import run_policy

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "extras"
FINAL = REPO / "results" / "final" / "policies"
PREFIX = {"L1": "l1", "L2_4": "l2_4w", "L2_12": "l2_12w"}

# Per level: DP training episodes, validation episodes for model choice,
# BC episodes, DAgger rounds and episodes per round, validation episodes for
# the per-round curve.
SIZES: dict[str, dict[str, int]] = {
    "L1": {"dp_train": 6000, "dp_val": 1000, "bc": 1500, "rounds": 4, "per_round": 750, "curve_val": 500},
    "L2_4": {"dp_train": 1500, "dp_val": 300, "bc": 400, "rounds": 4, "per_round": 200, "curve_val": 150},
    "L2_12": {"dp_train": 500, "dp_val": 100, "bc": 0, "rounds": 0, "per_round": 0, "curve_val": 0},
}
RIDGES = (1.0, 30.0, 300.0)
DP_TRAJECTORIES = 128


def _score(level: str, env, factory, eval_set, name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    frame = run_policy(env, factory, eval_set, policy_name=name)
    episodes, summary = score_frame(frame, level)
    return frame, episodes, summary


def _column(level: str) -> str:
    return "trading_profit" if level in {"L0", "L1"} else "terminal_wealth"


def _saved_episodes(level: str, name: str) -> pd.DataFrame:
    return pd.read_csv(FINAL / level / f"{PREFIX[level]}_{name}" / "episodes.csv.gz")


def _paired(level: str, episodes: pd.DataFrame) -> dict[str, Any]:
    """Paired differences against the saved test results of the main run."""
    column = _column(level)
    out: dict[str, Any] = {}
    bayes_name = "bayesian_b1" if level == "L1" else "bayesian_b"
    reference = _saved_episodes(level, bayes_name)
    out["vs_bayesian"] = paired_episode_difference(episodes, reference, column=column)
    dqn = [_saved_episodes(level, f"dqn_seed{seed}") for seed in range(42, 47)]
    average = dqn[0][["episode"]].copy()
    average[column] = np.mean([d.sort_values("episode")[column].to_numpy() for d in dqn], axis=0)
    out["vs_dqn_five_seed_average"] = paired_episode_difference(episodes, average, column=column)
    return out


def run_fitted_dp(level: str, workers: int) -> dict[str, Any]:
    size = SIZES[level]
    env_level, n_weeks = LEVELS[level]
    started = time.time()
    train = build_eval_set(level, "train", n_episodes=size["dp_train"])
    feats, ratios, valid = fitted_dp.collect(
        train, n_trajectories=DP_TRAJECTORIES, seed=0, workers=workers
    )
    val = build_eval_set(level, "validation", n_episodes=size["dp_val"])
    env = make_env(level, "ppo", obs_mode="min")
    kappa = bayesian_kappa(level)
    choices = []
    best_model, best_score = None, -np.inf
    for ridge in RIDGES:
        model = fitted_dp.fit_backward(
            feats, ratios, valid, n_trajectories=DP_TRAJECTORIES, ridge=ridge
        )
        _, _, summary = _score(level, env, lambda m=model: fitted_dp.FittedDPPolicy(m, kappa=kappa), val, "fitted_dp")
        choices.append({"ridge": ridge, "validation_primary": summary["mean_primary"]})
        print(f"[{level}] fitted_dp ridge={ridge}: {summary['mean_primary']:.0f}", flush=True)
        if summary["mean_primary"] > best_score:
            best_model, best_score = model, summary["mean_primary"]
    assert best_model is not None
    test = build_eval_set(level, "test")
    frame, episodes, summary = _score(
        level, env, lambda: fitted_dp.FittedDPPolicy(best_model, kappa=kappa), test, "fitted_dp"
    )
    extra = {
        "validation_choices": choices,
        "ridge": best_model.ridge,
        "n_trajectories": DP_TRAJECTORIES,
        "train_episodes": size["dp_train"],
        "seconds": time.time() - started,
        "paired": _paired(level, episodes),
    }
    folder = OUT / level / "fitted_dp"
    write_policy_result(folder, policy_name="fitted_dp", level_key=level, frame=frame, episodes=episodes, summary=summary, extra=extra)
    (folder / "model.json").write_text(json.dumps(best_model.to_json()), encoding="utf-8")
    return {"policy": "fitted_dp", **summary, **extra}


def run_imitation(level: str, workers: int) -> list[dict[str, Any]]:
    size = SIZES[level]
    env_level, n_weeks = LEVELS[level]
    kappa = bayesian_kappa(level)
    n_pool = size["bc"] + size["rounds"] * size["per_round"]
    started = time.time()
    env = make_env(level, "dqn", obs_mode="hist")
    curve_val = build_eval_set(level, "validation", n_episodes=size["curve_val"])
    common = {
        "level": level,
        "env_level": env_level,
        "n_weeks": n_weeks,
        "n_pool": n_pool,
        "kappa": kappa,
        "workers": workers,
    }
    obs, labels, _ = imitation.label_episodes(
        **common, start=0, stop=size["bc"], weights=None, beta=1.0, seed=0
    )
    weights = imitation.train_student(obs, labels, epochs=40, seed=0)
    snapshots = {"student_bc": weights}
    rounds: list[dict[str, Any]] = []
    _, _, summary = _score(level, env, lambda w=weights: imitation.StudentPolicy(w), curve_val, "student")
    rounds.append({"round": 0, "examples": int(len(labels)), "student_share": 0.0, "validation_primary": summary["mean_primary"]})
    print(f"[{level}] BC: validation {summary['mean_primary']:.0f} ({len(labels)} steps)", flush=True)
    cursor = size["bc"]
    for index in range(1, size["rounds"] + 1):
        new_obs, new_labels, by_student = imitation.label_episodes(
            **common,
            start=cursor,
            stop=cursor + size["per_round"],
            weights=weights,
            beta=0.0,
            seed=100 * index,
        )
        cursor += size["per_round"]
        obs = np.concatenate([obs, new_obs])
        labels = np.concatenate([labels, new_labels])
        weights = imitation.train_student(obs, labels, init=weights, epochs=20, seed=index)
        _, _, summary = _score(level, env, lambda w=weights: imitation.StudentPolicy(w), curve_val, "student")
        rounds.append(
            {
                "round": index,
                "examples": int(len(labels)),
                "student_share": float(by_student.mean()),
                "validation_primary": summary["mean_primary"],
            }
        )
        print(f"[{level}] DAgger round {index}: validation {summary['mean_primary']:.0f} ({len(labels)} steps)", flush=True)
    snapshots["student_dagger"] = weights

    test = build_eval_set(level, "test")
    results = []
    for name, w in snapshots.items():
        frame, episodes, summary = _score(level, env, lambda w=w, n=name: imitation.StudentPolicy(w, n), test, name)
        extra = {"rounds": rounds, "seconds": time.time() - started, "paired": _paired(level, episodes)}
        folder = OUT / level / name
        write_policy_result(folder, policy_name=name, level_key=level, frame=frame, episodes=episodes, summary=summary, extra=extra)
        np.savez(folder / "weights.npz", **w)
        results.append({"policy": name, **summary, **extra})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", default=["L1", "L2_4", "L2_12"], choices=sorted(SIZES))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip", nargs="*", default=[], choices=["fitted_dp", "imitation"])
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for level in args.levels:
        if (OUT / level / "fitted_dp" / "summary.json").exists() or "fitted_dp" in args.skip:
            pass
        else:
            rows.append(run_fitted_dp(level, args.workers))
        if SIZES[level]["bc"] and "imitation" not in args.skip and not (OUT / level / "student_dagger" / "summary.json").exists():
            rows.extend(run_imitation(level, args.workers))
    table = []
    for level in args.levels:
        for folder in sorted((OUT / level).glob("*")):
            summary_path = folder / "summary.json"
            if not summary_path.exists():
                continue
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            paired = payload.get("paired", {})
            table.append(
                {
                    "level": level,
                    "policy": folder.name,
                    "mean_primary": payload["mean_primary"],
                    "median_primary": payload["median_primary"],
                    "diff_vs_bayesian": paired.get("vs_bayesian", {}).get("mean_diff"),
                    "diff_vs_bayesian_lo": paired.get("vs_bayesian", {}).get("ci95_lo"),
                    "diff_vs_bayesian_hi": paired.get("vs_bayesian", {}).get("ci95_hi"),
                    "diff_vs_dqn": paired.get("vs_dqn_five_seed_average", {}).get("mean_diff"),
                    "diff_vs_dqn_lo": paired.get("vs_dqn_five_seed_average", {}).get("ci95_lo"),
                    "diff_vs_dqn_hi": paired.get("vs_dqn_five_seed_average", {}).get("ci95_hi"),
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
