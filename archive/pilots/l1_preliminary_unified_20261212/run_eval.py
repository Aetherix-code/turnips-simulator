"""Preliminary L1 validation of existing policies. Evaluation only.

Does not call model.learn(), does not train, and does not read the test split.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO

from turnip.agents.dqn import DQNPolicy
from turnip.agents.ppo import PPOPolicy
from turnip.agents.ppo_recurrent import RecurrentPPOPolicy, load_recurrent_ppo
from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.bayes.policy import BayesianPolicy, BayesianPolicyStats
from turnip.env import TurnipEnv
from turnip.eval_sets import build_split_set
from turnip.metrics import cvar, losing_share, paired_difference
from turnip.rollout import run_policy

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
N_EPISODES = 500
VALIDATION_SEED = 200_001
BOOTSTRAP_SEED = 200_001
N_BOOT = 2_000
BAYES_SEED = 0
BAYES_TRAJECTORIES = 512
BAYES_KAPPA = 0.9
THRESHOLD_THETA = 2.0

# Completed first-run recurrent artifacts. The later main-path copies are not used.
RECURRENT_DIRECT_SHA = "8f3b89dd0290ecfdc129011095295ea122b85d632cf02ec3b2b33f7a7e81009e"
RECURRENT_CURRICULUM_SHA = "04aa5a18d1b6e7309380f68de615e5c1b1230077db1c70eb4b307c6931e833cf"

MODELS = (
    {
        "name": "dqn_direct",
        "family": "dqn",
        "path": ROOT / "results" / "models" / "dqn_l1_hist_direct_200k.zip",
        "obs_mode": "hist",
        "loader": "dqn",
        "role": "playable",
        "expected_sha256": None,
        "log_note": "Saved counter is the model's num_timesteps. No separate direct-training log is read.",
    },
    {
        "name": "dqn_curriculum",
        "family": "dqn",
        "path": ROOT / "results" / "models" / "dqn_l1_hist_curriculum_100k.zip",
        "obs_mode": "hist",
        "loader": "dqn",
        "role": "playable",
        "expected_sha256": None,
        "log_note": (
            "Curriculum log records a completed seller stage of 100000 steps and a "
            "completed fine-tune of 100000 steps with reset_num_timesteps=True. "
            "The zip counter is the fine-tune counter, not the sum of the two stages."
        ),
    },
    {
        "name": "ppo_direct",
        "family": "ppo",
        "path": ROOT / "results" / "models" / "ppo_l1_direct_200k_seed42.zip",
        "obs_mode": "min",
        "loader": "ppo",
        "role": "playable",
        "expected_sha256": None,
        "log_note": "Direct memoryless PPO, filename seed 42. Timesteps taken from the loaded model.",
    },
    {
        "name": "ppo_curriculum",
        "family": "ppo",
        "path": ROOT / "results" / "models" / "ppo_l1_curriculum_100k.zip",
        "obs_mode": "min",
        "loader": "ppo",
        "role": "playable",
        "expected_sha256": None,
        "log_note": (
            "Curriculum log records absolute_timesteps 200192 after a fine-tune "
            "that did not reset the timestep counter. Seed 42 is the reusable model; "
            "seed 43 and seed 44 files are not evaluated."
        ),
    },
    {
        "name": "recurrent_ppo_direct",
        "family": "recurrent_ppo",
        "path": ROOT
        / "results"
        / "models"
        / "_keep_first_run"
        / "ppo_l1_recurrent_direct_200k.zip",
        "obs_mode": "min",
        "loader": "recurrent",
        "role": "playable",
        "expected_sha256": RECURRENT_DIRECT_SHA,
        "log_note": "First-run backup only. The later main-path zip is not loaded.",
    },
    {
        "name": "recurrent_ppo_curriculum",
        "family": "recurrent_ppo",
        "path": ROOT
        / "results"
        / "models"
        / "_keep_first_run"
        / "ppo_l1_recurrent_curriculum_100k.zip",
        "obs_mode": "min",
        "loader": "recurrent",
        "role": "playable",
        "expected_sha256": RECURRENT_CURRICULUM_SHA,
        "log_note": "First-run backup only. No completed curriculum zip exists on the main path.",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")


def make_env(obs_mode: str) -> TurnipEnv:
    return TurnipEnv(
        level="L1",
        n_weeks=1,
        obs_mode=obs_mode,
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )


class SundayRecorder:
    """Record the Sunday action without changing the wrapped decision."""

    def __init__(self, inner, bucket: list[int]) -> None:
        self.inner = inner
        self.bucket = bucket
        self.name = inner.name

    def reset(self, info) -> None:
        self.inner.reset(info)

    def act(self, obs, info) -> int:
        action = int(self.inner.act(obs, info))
        if int(info["phase"]) == 0:
            self.bucket.append(action)
        return action


def load_model(kind: str, path: Path):
    if kind == "dqn":
        return DQN.load(path, device="cpu")
    if kind == "ppo":
        return PPO.load(path, device="cpu")
    if kind == "recurrent":
        return load_recurrent_ppo(path)
    raise ValueError(kind)


def wrap(kind: str, model):
    if kind == "dqn":
        return DQNPolicy(model)
    if kind == "ppo":
        return PPOPolicy(model)
    if kind == "recurrent":
        return RecurrentPPOPolicy(model)
    raise ValueError(kind)


def scenario_key(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("episode")[["episode", "base", "pattern", "max_price"]].reset_index(
        drop=True
    )


def summarise(name: str, role: str, frame: pd.DataFrame, sunday: list[int], seconds: float) -> dict:
    profit = frame["profit"].to_numpy(dtype=np.float64)
    ratio = frame["profit_ratio"].to_numpy(dtype=np.float64)
    bought = frame["bought"].to_numpy(dtype=np.float64)
    spent = frame["spent"].to_numpy(dtype=np.float64)
    wealth = frame["wealth_start"].to_numpy(dtype=np.float64)
    defined = np.isfinite(ratio)
    sunday_arr = np.asarray(sunday, dtype=np.float64)
    return {
        "policy": name,
        "role": role,
        "n_weeks": int(len(frame)),
        "mean_profit_bells": float(np.mean(profit)),
        "median_profit_bells": float(np.median(profit)),
        "sd_profit_bells": float(np.std(profit, ddof=1)),
        "mean_profit_ratio": float(np.mean(ratio[defined])) if defined.any() else None,
        "n_profit_ratio_defined": int(defined.sum()),
        "losing_week_share": float(losing_share(profit)),
        "cvar5_bells": float(cvar(profit, alpha=0.05)),
        "purchase_frequency": float((bought > 0).mean()),
        "average_purchase_fraction": float(sunday_arr.mean() / 4.0) if sunday_arr.size else None,
        "mean_spent_bells": float(np.mean(spent)),
        "mean_spent_over_wealth_start": float(np.mean(spent / wealth)),
        "mean_sold": float(frame["sold"].mean()),
        "mean_spoiled": float(frame["spoiled"].mean()),
        "n_sunday_actions": int(sunday_arr.size),
        "sunday_actions": [int((sunday_arr == action).sum()) for action in range(5)]
        if sunday_arr.size
        else [],
        "never_purchased": bool((bought > 0).sum() == 0),
        "evaluation_runtime_seconds": float(seconds),
        "mean_runtime_seconds_per_week": float(seconds / len(frame)) if len(frame) else None,
    }


def add_ratio(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    bought = out["bought"].to_numpy(dtype=np.float64)
    base = out["base"].to_numpy(dtype=np.float64)
    profit = out["profit"].to_numpy(dtype=np.float64)
    denom = bought * base
    ratio = np.full(len(out), np.nan, dtype=np.float64)
    ok = denom > 0
    ratio[ok] = profit[ok] / denom[ok]
    out["profit_ratio"] = ratio
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("building validation_L1_1w", flush=True)
    eval_set = build_split_set("validation", level="L1", n_weeks=1, n_episodes=N_EPISODES)
    if eval_set.seed != VALIDATION_SEED or len(eval_set) != N_EPISODES:
        raise RuntimeError(f"unexpected eval set seed={eval_set.seed} n={len(eval_set)}")
    if eval_set.name != "validation_L1_1w":
        raise RuntimeError(f"unexpected eval set name {eval_set.name}")

    envs = {mode: make_env(mode) for mode in ("min", "hist")}
    loaded: dict[str, object] = {}
    model_meta: list[dict] = []

    for spec in MODELS:
        path: Path = spec["path"]
        record = {
            "name": spec["name"],
            "family": spec["family"],
            "path": str(path),
            "intended_observation_mode": spec["obs_mode"],
            "role": spec["role"],
            "log_note": spec["log_note"],
            "exists": path.is_file(),
            "status": "pending",
        }
        print(f"verify {spec['name']}", flush=True)
        if not path.is_file():
            record["status"] = "missing"
            model_meta.append(record)
            print(f"  MISSING {path}", flush=True)
            continue
        digest = sha256_file(path)
        record["sha256"] = digest
        record["bytes"] = path.stat().st_size
        expected = spec["expected_sha256"]
        if expected is not None and digest != expected:
            record["status"] = "checksum_mismatch"
            record["expected_sha256"] = expected
            model_meta.append(record)
            print(f"  CHECKSUM MISMATCH {digest}", flush=True)
            continue
        try:
            model = load_model(spec["loader"], path)
        except Exception as exc:  # noqa: BLE001 - report and continue
            record["status"] = "load_failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            model_meta.append(record)
            print(f"  LOAD FAILED {exc}", flush=True)
            continue
        obs_shape = [int(dim) for dim in model.observation_space.shape]
        env_shape = [int(dim) for dim in envs[spec["obs_mode"]].observation_space.shape]
        seed = getattr(model, "seed", None)
        record.update(
            {
                "saved_num_timesteps": int(model.num_timesteps),
                "training_seed": int(seed) if seed is not None else None,
                "training_seed_status": "saved_in_artifact" if seed is not None else "unavailable",
                "observation_shape": obs_shape,
                "eval_observation_shape": env_shape,
                "policy_class": type(model.policy).__name__,
            }
        )
        if obs_shape != env_shape:
            record["status"] = "observation_mismatch"
            model_meta.append(record)
            print(f"  OBS MISMATCH model={obs_shape} env={env_shape}", flush=True)
            continue
        if int(model.num_timesteps) < 90_000:
            record["status"] = "incomplete_timestep_count"
            model_meta.append(record)
            print(f"  INCOMPLETE steps={model.num_timesteps}", flush=True)
            continue
        record["status"] = "verified"
        loaded[spec["name"]] = (spec, model)
        model_meta.append(record)
        print(
            f"  ok steps={model.num_timesteps} seed={record['training_seed']} "
            f"obs={obs_shape} sha={digest[:12]}",
            flush=True,
        )

    frames: dict[str, pd.DataFrame] = {}
    summaries: list[dict] = []
    reference_key = None

    def run_named(name: str, role: str, env: TurnipEnv, factory, extra: dict | None = None) -> None:
        nonlocal reference_key
        week_path = OUT / f"weeks_{name}.csv"
        summary_path = OUT / f"summary_{name}.json"
        if week_path.exists() and summary_path.exists():
            frame = pd.read_csv(week_path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            print(f"reuse {name}", flush=True)
        else:
            sunday: list[int] = []

            def recorded_factory():
                return SundayRecorder(factory(), sunday)

            print(f"eval {name}", flush=True)
            started = time.perf_counter()
            frame = run_policy(env, recorded_factory, eval_set, policy_name=name, verbose_every=100)
            seconds = time.perf_counter() - started
            frame = add_ratio(frame)
            frame.to_csv(week_path, index=False)
            summary = summarise(name, role, frame, sunday, seconds)
            if extra:
                summary.update(extra)
            write_json(summary_path, summary)
            print(
                f"  {name} mean_profit={summary['mean_profit_bells']:.1f} "
                f"buy={summary['purchase_frequency']:.3f} seconds={seconds:.2f}",
                flush=True,
            )
        frames[name] = frame
        summaries.append(summary)
        key = scenario_key(frame)
        if reference_key is None:
            reference_key = key
        elif not key.equals(reference_key):
            raise RuntimeError(f"{name} did not see the same validation scenarios")

    run_named(
        "threshold",
        "playable",
        envs["min"],
        lambda: ThresholdPolicy(theta=THRESHOLD_THETA),
        {"theta": THRESHOLD_THETA, "observation_mode": "not_used"},
    )
    run_named(
        "hindsight_full_buy",
        "privileged_reference",
        envs["min"],
        HindsightPolicy,
        {
            "observation_mode": "privileged_future_prices",
            "deployable": False,
            "global_profit_upper_bound": False,
            "note": (
                "Buys the full Sunday quantity and sells at the best future price. "
                "It sees future prices. It is not a deployable policy and it is not "
                "a global profit upper bound when skipping a purchase is allowed."
            ),
        },
    )

    for name, (spec, model) in loaded.items():
        run_named(
            name,
            "playable",
            envs[spec["obs_mode"]],
            lambda model=model, kind=spec["loader"]: wrap(kind, model),
            {
                "observation_mode": spec["obs_mode"],
                "artifact_path": str(spec["path"]),
                "saved_num_timesteps": int(model.num_timesteps),
                "training_seed": int(model.seed) if model.seed is not None else None,
            },
        )

    bayes_stats = BayesianPolicyStats()

    def bayes_factory() -> BayesianPolicy:
        return BayesianPolicy(
            kappa=BAYES_KAPPA,
            n_trajectories=BAYES_TRAJECTORIES,
            seed=BAYES_SEED,
            stats=bayes_stats,
        )

    bayes_diag_path = OUT / "bayesian_diagnostics.json"
    if (OUT / "weeks_bayesian_b1.csv").exists() and bayes_diag_path.exists():
        print("reuse bayesian_b1", flush=True)
        frames["bayesian_b1"] = pd.read_csv(OUT / "weeks_bayesian_b1.csv")
        summaries.append(json.loads((OUT / "summary_bayesian_b1.json").read_text(encoding="utf-8")))
        key = scenario_key(frames["bayesian_b1"])
        if not key.equals(reference_key):
            raise RuntimeError("reused Bayesian weeks do not match the validation scenarios")
        bayes_diag = json.loads(bayes_diag_path.read_text(encoding="utf-8"))
    else:
        print("eval bayesian_b1", flush=True)
        sunday: list[int] = []

        def recorded_bayes():
            return SundayRecorder(bayes_factory(), sunday)

        started = time.perf_counter()
        frame = run_policy(
            envs["min"], recorded_bayes, eval_set, policy_name="bayesian_b1", verbose_every=50
        )
        seconds = time.perf_counter() - started
        frame = add_ratio(frame)
        frame.to_csv(OUT / "weeks_bayesian_b1.csv", index=False)
        summary = summarise("bayesian_b1", "playable", frame, sunday, seconds)
        summary.update(
            {
                "kappa": BAYES_KAPPA,
                "n_trajectories": BAYES_TRAJECTORIES,
                "prediction_seed": BAYES_SEED,
                "observation_mode": "public_price_and_filter",
            }
        )
        write_json(OUT / "summary_bayesian_b1.json", summary)
        frames["bayesian_b1"] = frame
        summaries.append(summary)
        key = scenario_key(frame)
        if not key.equals(reference_key):
            raise RuntimeError("Bayesian policy did not see the same validation scenarios")
        bayes_diag = {
            "policy": "bayesian_b1",
            "kappa": BAYES_KAPPA,
            "n_monte_carlo_trajectories": BAYES_TRAJECTORIES,
            "prediction_seed": BAYES_SEED,
            "prediction_seed_note": "Reseeded from this seed at the start of every week.",
            "zero_posterior_events": int(bayes_stats.zero_posterior_events),
            "prediction_calls": int(bayes_stats.prediction_calls),
            "n_weeks": int(len(frame)),
            "evaluation_runtime_seconds": float(seconds),
            "mean_runtime_seconds_per_week": float(seconds / len(frame)),
        }
        write_json(bayes_diag_path, bayes_diag)
        print(
            f"  bayesian_b1 mean_profit={summary['mean_profit_bells']:.1f} "
            f"calls={bayes_diag['prediction_calls']} "
            f"zero={bayes_diag['zero_posterior_events']} seconds={seconds:.2f}",
            flush=True,
        )

    combined = pd.concat(frames.values(), ignore_index=True)
    combined.to_csv(OUT / "weeks_all.csv", index=False)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(OUT / "summary.csv", index=False)

    threshold = frames["threshold"]
    paired_rows = []
    for name, frame in frames.items():
        if name == "threshold":
            continue
        role = "privileged_reference" if name == "hindsight_full_buy" else "playable"
        result = paired_difference(
            frame,
            threshold,
            column="profit",
            n_boot=N_BOOT,
            seed=BOOTSTRAP_SEED,
        )
        result.update(
            {
                "policy": name,
                "reference": "threshold",
                "role": role,
                "column": "profit",
                "difference": "policy_minus_threshold",
                "bootstrap_seed": BOOTSTRAP_SEED,
                "n_boot": N_BOOT,
                "resample": "paired_weekly_profit_differences",
            }
        )
        paired_rows.append(result)
        print(
            f"paired {name} mean={result['mean_diff']:.1f} "
            f"ci=({result['ci95_lo']:.1f}, {result['ci95_hi']:.1f}) n={result['n_pairs']}",
            flush=True,
        )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "paired_vs_threshold.csv", index=False)

    versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "gymnasium": version("gymnasium"),
        "pandas": version("pandas"),
        "scipy": version("scipy"),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "stable_baselines3": version("stable-baselines3"),
        "sb3_contrib": version("sb3-contrib"),
        "gymnasium_module": gymnasium.__version__,
    }
    metadata = {
        "task": "preliminary_l1_validation_unified",
        "dataset": eval_set.name,
        "split": "validation",
        "level": "L1",
        "n_weeks_per_episode": 1,
        "n_episodes": N_EPISODES,
        "validation_scenario_seed": eval_set.seed,
        "reward": "neutral",
        "auto_liquidate_last_slot": False,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOT,
        "bootstrap_method": (
            "Resample the 500 paired weekly profit differences with replacement. "
            "The interval is the 2.5 and 97.5 percentiles of the resampled means. "
            "It describes variation across these validation scenarios for the fixed "
            "models. It does not capture uncertainty across training seeds."
        ),
        "profit_ratio_definition": "profit / (bought * base); undefined when bought is 0",
        "profit_sd": "sample standard deviation, ddof=1",
        "cvar": "mean of the worst ceil(0.05 * n) weekly profits",
        "purchase_frequency": "share of weeks with bought > 0",
        "average_purchase_fraction": "mean Sunday action divided by 4",
        "models": model_meta,
        "threshold": {"theta": THRESHOLD_THETA},
        "bayesian_b1": bayes_diag,
        "hindsight": {
            "available": True,
            "privileged": True,
            "deployable": False,
            "global_profit_upper_bound_when_skipping_allowed": False,
        },
        "library_versions": versions,
        "learn_called": False,
        "test_split_accessed": False,
    }
    write_json(OUT / "metadata.json", metadata)
    print(f"saved {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
