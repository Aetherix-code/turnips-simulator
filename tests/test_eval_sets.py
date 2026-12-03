"""Evaluation-set tests: structure, determinism, persistence."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.eval_sets import (
    SPLIT_SEEDS,
    assert_transitions_consistent,
    build_eval_set,
    build_split_set,
    default_n_weeks,
)
from turnip.price_generator import N_SLOTS, Week


def test_shapes_and_structure() -> None:
    eval_set = build_eval_set(n_episodes=25, n_weeks=4, seed=11, name="unit")
    assert eval_set.n_episodes == 25
    assert eval_set.n_weeks == 4
    assert len(eval_set) == 25
    assert eval_set.prices.shape == (25, 4, N_SLOTS)
    assert eval_set.patterns.shape == (25, 4)
    assert (eval_set.prices > 0).all()
    assert ((eval_set.bases >= 90) & (eval_set.bases <= 110)).all()
    assert_transitions_consistent(eval_set)


def test_episode_returns_week_objects() -> None:
    eval_set = build_eval_set(n_episodes=3, n_weeks=2, seed=5)
    weeks = eval_set.episode(1)
    assert len(weeks) == 2
    assert all(isinstance(w, Week) for w in weeks)
    assert np.array_equal(weeks[0].prices, eval_set.prices[1, 0])
    assert weeks[1].pattern == eval_set.patterns[1, 1]


def test_pattern_chain_follows_the_previous_week() -> None:
    eval_set = build_eval_set(n_episodes=20, n_weeks=5, seed=7)
    for episode in range(eval_set.n_episodes):
        for week in range(1, eval_set.n_weeks):
            assert eval_set.prev_patterns[episode, week] == eval_set.patterns[episode, week - 1]


def test_determinism() -> None:
    first = build_eval_set(n_episodes=10, n_weeks=2, seed=99)
    second = build_eval_set(n_episodes=10, n_weeks=2, seed=99)
    assert np.array_equal(first.prices, second.prices)
    assert np.array_equal(first.patterns, second.patterns)


def test_different_seeds_differ() -> None:
    first = build_eval_set(n_episodes=10, n_weeks=1, seed=1)
    second = build_eval_set(n_episodes=10, n_weeks=1, seed=2)
    assert not np.array_equal(first.prices, second.prices)


def test_save_load_roundtrip(tmp_path) -> None:
    eval_set = build_eval_set(n_episodes=8, n_weeks=3, seed=13, name="roundtrip")
    path = eval_set.save(tmp_path / "set.npz")
    loaded = type(eval_set).load(path)
    assert loaded.name == "roundtrip"
    assert loaded.seed == eval_set.seed
    assert np.array_equal(loaded.prices, eval_set.prices)
    assert np.array_equal(loaded.prev_patterns, eval_set.prev_patterns)
    assert loaded.n_weeks == 3


def test_split_sets_use_disjoint_seeds_and_different_horizons() -> None:
    one_week = build_split_set("test", level="L1", n_episodes=5)
    four_weeks = build_split_set("test", level="L2", n_episodes=5, n_weeks=4)
    twelve_weeks = build_split_set("test", level="L2", n_episodes=5, n_weeks=12)
    assert one_week.seed != four_weeks.seed != twelve_weeks.seed
    assert one_week.n_weeks == 1
    assert four_weeks.n_weeks == 4
    assert twelve_weeks.n_weeks == 12
    # The 4-week test set is not a prefix of the 12-week one (different streams).
    assert not np.array_equal(four_weeks.prices[0, 0], twelve_weeks.prices[0, 0])


def test_split_seeds_are_disjoint_ranges() -> None:
    values = sorted(SPLIT_SEEDS.values())
    assert len(set(values)) == 3
    assert values[0] < values[1] < values[2]


def test_default_n_weeks() -> None:
    assert default_n_weeks("L0") == 1
    assert default_n_weeks("L1") == 1
    assert default_n_weeks("L2") == 4


def test_unknown_split_raises() -> None:
    with pytest.raises(ValueError):
        build_split_set("holdout", level="L1", n_episodes=1)


def test_invalid_shapes_raise() -> None:
    with pytest.raises(ValueError):
        build_eval_set(n_episodes=0, n_weeks=1, seed=0)
    eval_set = build_eval_set(n_episodes=2, n_weeks=1, seed=0)
    with pytest.raises(ValueError):
        type(eval_set)(
            patterns=eval_set.patterns,
            bases=eval_set.bases,
            prices=eval_set.prices[:, :, :5],
            prev_patterns=eval_set.prev_patterns,
            seed=0,
        )


def test_describe_mentions_the_size() -> None:
    text = build_eval_set(n_episodes=12, n_weeks=1, seed=0, name="demo").describe()
    assert "12 episodes" in text and "demo" in text
