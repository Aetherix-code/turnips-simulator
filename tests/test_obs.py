"""Observation layout tests: sizes, bounds, and the meaning of each block."""

from __future__ import annotations

import numpy as np
import pytest

from turnip import obs as obs_module
from turnip.env import TurnipEnv
from turnip.obs import ObsContext, build_observation
from turnip.price_generator import N_SLOTS


@pytest.mark.parametrize(
    ("obs_mode", "level", "expected"),
    [
        ("min", "L1", 17),
        ("min", "L2", 18),
        ("hist", "L1", 41),
        ("hist", "L2", 54),
        ("belief", "L1", 22),
        ("belief", "L2", 23),
        ("pattern_known", "L0", 21),
    ],
)
def test_observation_dimensions(obs_mode, level, expected) -> None:
    assert obs_module.obs_dim(obs_mode, level) == expected


def test_layout_covers_the_vector_without_gaps() -> None:
    for obs_mode in ("min", "hist", "pattern_known"):
        for level in ("L0", "L1", "L2") if obs_mode == "pattern_known" else ("L1", "L2"):
            if obs_mode == "pattern_known" and level != "L0":
                continue
            layout = obs_module.obs_layout(obs_mode, level)
            offset = 0
            for slice_ in layout.values():
                assert slice_.start == offset
                offset = slice_.stop
            assert offset == obs_module.obs_dim(obs_mode, level)


def test_bounds_are_finite_and_ordered() -> None:
    for obs_mode, level in [("min", "L1"), ("hist", "L2"), ("belief", "L1")]:
        low, high = obs_module.obs_bounds(obs_mode, level)
        assert np.all(low < high)
        assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))
        assert low.dtype == np.float32 and high.dtype == np.float32


@pytest.mark.parametrize(
    ("level", "n_weeks", "obs_mode"),
    [("L1", 1, "min"), ("L2", 2, "hist")],
)
def test_env_observations_stay_inside_the_space(level, n_weeks, obs_mode) -> None:
    env = TurnipEnv(level=level, n_weeks=n_weeks, obs_mode=obs_mode, seed=4)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    for action in [4, 4, 4, 0, 2, 4, 0, 0, 0, 4, 0, 0, 0] * n_weeks:
        obs, _, terminated, _, _ = env.step(action)
        assert env.observation_space.contains(obs)
        if terminated:
            break


def _context(**overrides) -> ObsContext:
    defaults = dict(
        obs_mode="min",
        level="L1",
        phase=0,
        week_index=0,
        n_weeks=1,
        base=100,
        price_ratio=1.0,
        held=0,
        bells=100_000.0,
        budget=100_000.0,
        history_ratios=np.zeros(N_SLOTS),
        history_mask=np.zeros(N_SLOTS),
        prev_week_ratios=np.zeros(N_SLOTS),
    )
    defaults.update(overrides)
    return ObsContext(**defaults)


def test_phase_onehot_on_sunday() -> None:
    obs = build_observation(_context(phase=0))
    layout = obs_module.obs_layout("min", "L1")
    onehot = obs[layout["phase_onehot"]]
    assert onehot[0] == 1.0 and onehot.sum() == 1.0


def test_phase_onehot_on_saturday_pm() -> None:
    obs = build_observation(_context(phase=N_SLOTS, price_ratio=0.75))
    layout = obs_module.obs_layout("min", "L1")
    onehot = obs[layout["phase_onehot"]]
    assert onehot[N_SLOTS] == 1.0


def test_inventory_and_wealth_normalisation() -> None:
    ctx = _context(held=500, bells=50_000.0, budget=100_000.0, base=100)
    obs = build_observation(ctx)
    layout = obs_module.obs_layout("min", "L1")
    # held * base / B0 = 500 * 100 / 100_000 = 0.5
    assert obs[layout["inventory_ratio"]][0] == pytest.approx(0.5)
    assert obs[layout["wealth_scaled"]][0] == pytest.approx(0.5)


def test_values_are_clipped_to_the_declared_bounds() -> None:
    ctx = _context(held=10_000, bells=10_000_000.0, price_ratio=99.0)
    obs = build_observation(ctx)
    low, high = obs_module.obs_bounds("min", "L1")
    assert np.all(obs >= low) and np.all(obs <= high)


def test_week_fraction_only_on_l2() -> None:
    assert "week_fraction" not in obs_module.obs_layout("min", "L1")
    assert "week_fraction" in obs_module.obs_layout("min", "L2")


def test_belief_mode_without_belief_raises() -> None:
    ctx = _context(obs_mode="belief")
    with pytest.raises(ValueError, match="belief"):
        build_observation(ctx)


def test_unknown_mode_or_level_raises() -> None:
    with pytest.raises(ValueError):
        obs_module.feature_blocks("nope", "L1")
    with pytest.raises(ValueError):
        obs_module.feature_blocks("min", "L9")
