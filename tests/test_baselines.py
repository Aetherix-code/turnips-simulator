"""Baseline-policy tests, including the end-to-end ordering check."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.baselines import (
    FixedSlotPolicy,
    HindsightPolicy,
    RandomPolicy,
    ThresholdPolicy,
    default_policy_factories,
)
from turnip.env import TurnipEnv
from turnip.eval_sets import build_eval_set
from turnip.metrics import add_derived_columns, summarize_frame
from turnip.policy import Policy
from turnip.price_generator import N_SLOTS, Week
from turnip.rollout import run_policies


def week_of(prices, *, base: int = 100, pattern: int = 0) -> Week:
    return Week(pattern=pattern, base=base, prices=np.asarray(prices, dtype=np.int64))


def test_policies_satisfy_the_protocol() -> None:
    for policy in (RandomPolicy(), FixedSlotPolicy(3), ThresholdPolicy(2.0), HindsightPolicy()):
        assert isinstance(policy, Policy)
        assert isinstance(policy.name, str)


def test_random_policy_returns_legal_actions() -> None:
    policy = RandomPolicy(seed=3)
    actions = {policy.act(np.zeros(1), {}) for _ in range(200)}
    assert actions <= {0, 1, 2, 3, 4}


def test_threshold_policy_waits_below_and_sells_above() -> None:
    policy = ThresholdPolicy(2.0)

    def info(phase: int, ratio: float, held: int = 10):
        return {"state": {"phase": phase, "price_ratio": ratio, "held": held}}

    assert policy.act(np.zeros(1), info(0, 1.0)) == 4  # Sunday: buy everything
    assert policy.act(np.zeros(1), info(1, 1.9)) == 0  # below theta: wait
    assert policy.act(np.zeros(1), info(1, 2.0)) == 4  # at theta: sell everything
    assert policy.act(np.zeros(1), info(N_SLOTS, 0.7)) == 4  # last slot: sell anyway
    assert policy.act(np.zeros(1), info(3, 2.5, held=0)) == 0  # nothing to sell


def test_partial_threshold_sells_half() -> None:
    policy = ThresholdPolicy(theta=3.0, partial_threshold=1.5)
    info = {"state": {"phase": 2, "price_ratio": 1.6, "held": 10}}
    assert policy.act(np.zeros(1), info) == 2


def test_invalid_threshold_parameters() -> None:
    with pytest.raises(ValueError):
        ThresholdPolicy(0.0)
    with pytest.raises(ValueError):
        ThresholdPolicy(2.0, fallback_slot=12)


def test_fixed_slot_policy_sells_at_its_slot() -> None:
    prices = [90, 95, 100, 105, 110, 120, 130, 120, 110, 100, 95, 90]
    env = TurnipEnv(level="L1", B0=10_000)
    policy = FixedSlotPolicy(6)
    obs, info = env.reset(options={"weeks": [week_of(prices)]})
    policy.reset(info)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy.act(obs, info))
    record = env.week_log[0]
    assert record["bought"] == 100
    assert record["revenue"] == 100 * prices[6]
    assert record["spoiled"] == 0


def test_threshold_policy_sells_at_the_first_slot_above_theta() -> None:
    prices = [90, 95, 240, 110, 200, 120, 130, 120, 110, 100, 95, 90]
    env = TurnipEnv(level="L1", B0=10_000)
    policy = ThresholdPolicy(2.0)
    obs, info = env.reset(options={"weeks": [week_of(prices)]})
    policy.reset(info)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy.act(obs, info))
    record = env.week_log[0]
    assert record["revenue"] == 100 * 240  # slot 2 is the first price >= 2 * base


def test_hindsight_policy_sells_at_the_best_slot() -> None:
    prices = [90, 95, 100, 105, 330, 120, 130, 120, 110, 100, 95, 90]
    env = TurnipEnv(level="L1", B0=10_000)
    policy = HindsightPolicy()
    obs, info = env.reset(options={"weeks": [week_of(prices)]})
    policy.reset(info)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy.act(obs, info))
    record = env.week_log[0]
    assert record["revenue"] == 100 * 330
    assert record["profit"] == 100 * (330 - 100)


def test_default_policy_factories_cover_the_suite() -> None:
    factories = default_policy_factories()
    assert "random" in factories
    assert "hindsight" in factories
    assert sum(name.startswith("fixed_slot_") for name in factories) == N_SLOTS
    assert any(name.startswith("threshold_") for name in factories)


@pytest.mark.parametrize("n_weeks", [1, 3])
def test_ordering_on_a_small_evaluation_set(n_weeks) -> None:
    """random < best fixed slot < threshold rule < hindsight (spec section 4.4)."""
    eval_set = build_eval_set(n_episodes=400, n_weeks=n_weeks, seed=555)
    env = TurnipEnv(level="L2" if n_weeks > 1 else "L1", n_weeks=n_weeks)
    factories = {
        "random": lambda: RandomPolicy(seed=0),
        "fixed_slot_04": lambda: FixedSlotPolicy(4),
        "threshold_2.00": lambda: ThresholdPolicy(2.0),
        "hindsight": lambda: HindsightPolicy(),
    }
    frame = run_policies(env, factories, eval_set)
    summary = summarize_frame(frame, n_boot=200).set_index("policy")
    ratio = summary["mean_profit_ratio"]

    assert ratio["hindsight"] == ratio.max()
    assert ratio["threshold_2.00"] > ratio["fixed_slot_04"] > ratio["random"]


def test_no_policy_beats_hindsight() -> None:
    eval_set = build_eval_set(n_episodes=300, n_weeks=1, seed=77)
    env = TurnipEnv(level="L1")
    factories = default_policy_factories(thresholds=(1.5, 2.0, 2.5))
    frame = add_derived_columns(run_policies(env, factories, eval_set))
    per_policy = frame.groupby("policy")["profit_ratio"].mean()
    assert per_policy["hindsight"] == per_policy.max()
