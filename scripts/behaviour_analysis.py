"""Describe what the final L1 agents do: when they sell and profit by hidden pattern.

Replays the saved final models on the test weeks, checks that every replayed profit
equals the saved one, and writes ``results/extras/behaviour_L1.json``. Descriptive
only: nothing here is used for tuning or selection.

Run from the repository root::

    python scripts/behaviour_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO

from turnip.agents.double_dqn import DoubleDQN
from turnip.evaluate import build_eval_set, make_env

REPO = Path(__file__).resolve().parents[1]
POLICIES = REPO / "results" / "final" / "policies" / "L1"
OUT = REPO / "results" / "extras" / "behaviour_L1.json"
SEEDS = range(42, 47)
AGENTS = {
    "dqn": (DoubleDQN, "hist"),
    "ppo": (PPO, "min"),
    "ppo_recurrent": (RecurrentPPO, "min"),
}
REFERENCES = {
    "bayes": POLICIES / "l1_bayesian_b1",
    "dagger": REPO / "results" / "extras" / "L1" / "student_dagger",
    "threshold": POLICIES / "l1_threshold_2.00",
    "hindsight": POLICIES / "l1_hindsight",
}


def saved_profits(directory: Path) -> np.ndarray:
    frame = pd.read_csv(directory / "episodes.csv.gz").sort_values("episode")
    return frame["trading_profit"].to_numpy()


def replay_actions(model, algorithm: str, obs_mode: str, eval_set) -> np.ndarray:
    """Deterministic actions for all weeks in lockstep, shape (weeks, 13)."""
    n = len(eval_set)
    envs = [make_env("L1", algorithm, obs_mode=obs_mode, seed=0) for _ in range(n)]
    obs = np.stack(
        [
            env.reset(options={"weeks": weeks})[0]
            for env, weeks in zip(envs, eval_set.episodes(), strict=True)
        ]
    )
    actions, state, start, done = [], None, np.ones(n, bool), False
    while not done:
        if algorithm == "ppo_recurrent":
            action, state = model.predict(
                obs, state=state, episode_start=start, deterministic=True
            )
        else:
            action, _ = model.predict(obs, deterministic=True)
        start = np.zeros(n, bool)
        actions.append(action)
        steps = [env.step(int(a)) for env, a in zip(envs, action, strict=True)]
        obs = np.stack([step[0] for step in steps])
        done = steps[0][2] or steps[0][3]
    return np.stack(actions, axis=1)


def main() -> None:
    torch.set_num_threads(1)
    eval_set = build_eval_set("L1", "test")
    patterns = eval_set.patterns[:, 0]
    prices = eval_set.prices[:, 0]
    bases = eval_set.bases[:, 0]

    def by_pattern(profit: np.ndarray) -> list[float]:
        return [float(profit[patterns == k].mean()) for k in range(4)]

    result: dict = {"weeks_per_pattern": np.bincount(patterns).tolist()}
    for algorithm, (cls, obs_mode) in AGENTS.items():
        per_seed = []
        for seed in SEEDS:
            path = REPO / "results" / "train" / "final" / "L1" / algorithm
            model = cls.load(path / f"seed{seed}" / "model.zip", device="cpu")
            actions = replay_actions(model, algorithm, obs_mode, eval_set)

            held = (100_000 * actions[:, 0] // (4 * bases)).astype(int)
            bought = held.sum()
            cash = 100_000 - held * bases
            sold = np.zeros((len(eval_set), 12))
            for slot in range(12):
                sold[:, slot] = held * actions[:, slot + 1] // 4
                held = held - sold[:, slot].astype(int)
                cash = cash + sold[:, slot].astype(int) * prices[:, slot]
            profit = cash - 100_000

            saved = saved_profits(POLICIES / f"l1_{algorithm}_seed{seed}")
            if not np.array_equal(profit, saved):
                raise RuntimeError(f"replay differs from saved results: {algorithm} {seed}")
            share = sold.sum(axis=0) / sold.sum()
            per_seed.append(
                {
                    "sold_mon_tue": share[:4].sum(),
                    "sold_wed_thu": share[4:8].sum(),
                    "sold_fri_sat": share[8:].sum(),
                    "spoiled": held.sum() / bought,
                    "profit_by_pattern": by_pattern(profit),
                }
            )
            print(f"{algorithm} seed {seed}: replay matches")
        result[algorithm] = {
            key: np.mean([row[key] for row in per_seed], axis=0).tolist()
            for key in per_seed[0]
        }
    for name, directory in REFERENCES.items():
        result[name] = {"profit_by_pattern": by_pattern(saved_profits(directory))}

    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
