"""Tests for the fitted backward-induction rule and the imitation tools."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.baselines import FixedSlotPolicy
from turnip.eval_sets import build_split_set
from turnip.evaluate import make_env
from turnip.fitted_dp import (
    N_BASE_FEATURES,
    N_DECISION_SLOTS,
    ContinuationModel,
    FittedDPPolicy,
    expand,
    fit_backward,
)
from turnip.rollout import run_policy

N_TERMS = 1 + N_BASE_FEATURES + N_BASE_FEATURES * (N_BASE_FEATURES + 1) // 2


def _constant_model(value: float) -> ContinuationModel:
    coefficients = np.zeros((N_DECISION_SLOTS, N_TERMS))
    coefficients[:, 0] = value
    return ContinuationModel(
        coefficients=coefficients,
        mean=np.zeros((N_DECISION_SLOTS, N_BASE_FEATURES)),
        scale=np.ones((N_DECISION_SLOTS, N_BASE_FEATURES)),
        n_trajectories=8,
        ridge=1.0,
    )


def test_expand_has_constant_linear_and_pairwise_terms() -> None:
    raw = np.arange(1.0, N_BASE_FEATURES + 1)
    out = expand(raw)
    assert out.shape == (N_TERMS,)
    assert out[0] == 1.0
    assert np.allclose(out[1 : 1 + N_BASE_FEATURES], raw)
    assert out[1 + N_BASE_FEATURES] == raw[0] ** 2


def test_fit_backward_is_finite_and_round_trips_through_json() -> None:
    rng = np.random.default_rng(0)
    rows = 400
    feats = rng.normal(size=(rows, N_DECISION_SLOTS, N_BASE_FEATURES))
    ratios = 1.0 + 0.3 * rng.random((rows, 12))
    valid = np.ones((rows, N_DECISION_SLOTS), dtype=bool)
    model = fit_backward(feats, ratios, valid, n_trajectories=8, ridge=1.0)
    assert np.isfinite(model.coefficients).all()
    again = ContinuationModel.from_json(model.to_json())
    raw = feats[0, 3]
    assert again.value(3, raw) == pytest.approx(model.value(3, raw))


def test_fit_backward_learns_that_waiting_is_worth_the_mean_when_features_are_noise() -> None:
    rng = np.random.default_rng(1)
    rows = 4000
    feats = rng.normal(size=(rows, N_DECISION_SLOTS, N_BASE_FEATURES))
    ratios = np.full((rows, 12), 1.0)
    ratios[:, 11] = 1.5
    valid = np.ones((rows, N_DECISION_SLOTS), dtype=bool)
    model = fit_backward(feats, ratios, valid, n_trajectories=8, ridge=1.0)
    # Prices before Saturday are 1.0 and Saturday pays 1.5, so waiting is
    # worth 1.5 at every slot and the rule never sells early.
    assert model.value(0, feats[0, 0]) == pytest.approx(1.5, abs=0.05)


def test_policy_with_extreme_continuation_values_matches_fixed_slots() -> None:
    eval_set = build_split_set("validation", level="L1", n_episodes=4, n_weeks=1)
    env = make_env("L1", "ppo", obs_mode="min")
    never = run_policy(env, lambda: FittedDPPolicy(_constant_model(1e9)), eval_set)
    late = run_policy(env, lambda: FixedSlotPolicy(slot=11), eval_set)
    always = run_policy(env, lambda: FittedDPPolicy(_constant_model(-1e9)), eval_set)
    early = run_policy(env, lambda: FixedSlotPolicy(slot=0), eval_set)
    assert never["profit"].tolist() == late["profit"].tolist()
    assert always["profit"].tolist() == early["profit"].tolist()


def test_student_forward_and_training() -> None:
    from turnip.imitation import StudentPolicy, forward, train_student

    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 6)).astype(np.float32)
    y = np.where(x[:, 0] > 0, 4, 0).astype(np.int64)
    weights = train_student(x, y, epochs=60, seed=0)
    logits = forward(weights, x)
    assert logits.shape == (600, 5)
    assert (logits.argmax(axis=1) == y).mean() > 0.95
    assert StudentPolicy(weights).act(x[0], {}) in {0, 4}
