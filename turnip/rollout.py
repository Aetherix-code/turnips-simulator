"""Running policies over a fixed evaluation set.

This is the only place where the environment, the policy interface and the
metrics meet, so that every agent (baselines now, RL later) is evaluated by
exactly the same code path.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping

import numpy as np
import pandas as pd

from turnip.env import TurnipEnv
from turnip.eval_sets import EvalSet
from turnip.policy import PolicyFactory

RECORD_FIELDS: tuple[str, ...] = (
    "week_index",
    "pattern",
    "pattern_name",
    "base",
    "bought",
    "sold",
    "spent",
    "revenue",
    "profit",
    "spoiled",
    "forced_sold",
    "wealth_start",
    "wealth_end",
    "max_price",
    "best_slot",
)


def run_policy(
    env: TurnipEnv,
    factory: PolicyFactory,
    eval_set: EvalSet,
    *,
    policy_name: str | None = None,
    verbose_every: int = 0,
) -> pd.DataFrame:
    """Run one policy over every episode of ``eval_set``; return per-week rows.

    The same ``env`` object is reused (``reset`` replays the fixed weeks), which
    is what guarantees common random numbers across agents.
    """
    rows: list[dict] = []
    reported = policy_name
    for index, weeks in enumerate(eval_set.episodes()):
        obs, info = env.reset(options={"weeks": weeks})
        policy = factory()
        if reported is None:
            reported = getattr(policy, "name", "policy")
        policy.reset(info)

        terminated = truncated = False
        while not (terminated or truncated):
            action = int(policy.act(obs, info))
            obs, _reward, terminated, truncated, info = env.step(action)

        for record in env.week_log:
            row = {"policy": reported, "episode": index}
            row.update({field: record[field] for field in RECORD_FIELDS})
            rows.append(row)
        if verbose_every and (index + 1) % verbose_every == 0:
            print(f"  {reported}: {index + 1}/{len(eval_set)} episodes", file=sys.stderr)

    name = reported or "policy"
    frame = pd.DataFrame(rows)
    if frame.empty:  # pragma: no cover - only if the eval set is empty
        frame = pd.DataFrame(columns=["policy", "episode", *RECORD_FIELDS])
    frame["policy"] = frame["policy"].fillna(name)
    return frame


def run_policies(
    env: TurnipEnv,
    factories: Mapping[str, PolicyFactory],
    eval_set: EvalSet,
    *,
    verbose: bool = False,
) -> pd.DataFrame:
    """Run several policies on the same evaluation set and concatenate the results."""
    frames = []
    for name, factory in factories.items():
        if verbose:
            print(f"running {name} ...", file=sys.stderr)
        frames.append(run_policy(env, factory, eval_set, policy_name=name))
    return pd.concat(frames, ignore_index=True)


def evaluate_actions(
    env: TurnipEnv,
    eval_set: EvalSet,
    actions_fn,
    *,
    policy_name: str = "scripted",
) -> pd.DataFrame:
    """Evaluate a bare callable ``actions_fn(obs, info) -> int``.

    Convenience wrapper (mostly for tests and quick experiments); it adapts the
    callable to the :class:`turnip.policy.Policy` protocol.
    """

    class _CallablePolicy:
        name = policy_name

        def reset(self, info: Mapping[str, object]) -> None:
            return None

        def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
            return int(actions_fn(obs, info))

    return run_policy(env, _CallablePolicy, eval_set, policy_name=policy_name)
