"""Regression tests for the Double DQN target, belief feature, L0 reference, and curriculum."""

from __future__ import annotations

import numpy as np
import pytest
import torch as th

from turnip.agents.double_dqn import double_dqn_target
from turnip.bayes.likelihood import price_fractions
from turnip.evaluate import build_eval_set, evaluate_reference, make_env, score_frame
from turnip.price_generator import intceil
from turnip.train import train_run


class _Fixed(th.nn.Module):
    def __init__(self, values: list[list[float]]) -> None:
        super().__init__()
        self.values = th.tensor(values)

    def forward(self, _obs: th.Tensor) -> th.Tensor:
        return self.values


def test_double_dqn_selects_online_and_evaluates_on_target() -> None:
    online = _Fixed([[1.0, 5.0], [9.0, 0.0]])
    target = _Fixed([[100.0, 2.0], [3.0, 200.0]])
    rewards = th.tensor([[1.0], [1.0]])
    dones = th.tensor([[0.0], [1.0]])
    result = double_dqn_target(online, target, th.zeros(2, 1), rewards, dones, 0.5)
    # Row 0: online picks action 1, target rates it 2 (vanilla DQN would use 100).
    assert result.tolist() == [[2.0], [1.0]]


def test_belief_expected_maximum_is_a_ratio_inside_the_box() -> None:
    env = make_env("L1", "ppo", obs_mode="belief", belief_settings={"n_trajectories": 8})
    obs, _ = env.reset(options={"weeks": build_eval_set("L1", "validation", n_episodes=1).episode(0)})
    assert 0.4 < float(obs[-1]) < 6.0


def test_known_pattern_reference_is_not_the_hidden_pattern_one() -> None:
    eval_set = build_eval_set("L0", "validation", n_episodes=60)
    means = []
    for name, level in (("bayesian_known", "L0"), ("bayesian_b1", "L1")):
        frame, _, _ = evaluate_reference(name, level, eval_set, kappa=1.0)
        means.append(score_frame(frame, level)[1]["mean_primary"])
    assert means[0] != means[1]


def test_multi_week_training_uses_the_curriculum_by_default() -> None:
    result = train_run(algorithm="dqn", level_key="L2_4", seed=0, steps=128, curve_episodes=1)
    assert result["protocol"] == "curriculum"
    assert result["actual_steps"] == 128


def test_price_fractions_match_the_generator() -> None:
    """The cached thresholds give the same bin shares as evaluating the generator."""
    base, price = 97, 81
    edges = np.linspace(0.8, 0.9, 21)
    shares = price_fractions(price, base, edges[:-1], edges[1:])
    for low, high, share in zip(edges[:-1], edges[1:], shares, strict=True):
        points = low + (high - low) * (np.arange(20_000) + 0.5) / 20_000
        counted = np.mean([intceil(point * base) == price for point in points])
        assert share == pytest.approx(counted, abs=1e-4)
