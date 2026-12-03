"""Configuration loading and persistence."""

from __future__ import annotations

import pytest
import yaml

from turnip.config import (
    ASSUMPTIONS,
    CONFIG_DIR,
    EnvConfig,
    env_config_for,
    eval_set_spec,
    load_config,
    save_config,
)


def test_default_config_exists_and_has_the_expected_keys() -> None:
    config = load_config()
    for key in ("defaults", "levels", "seeds", "eval_sets", "assumptions"):
        assert key in config
    assert (CONFIG_DIR / "env.yaml").exists()


@pytest.mark.parametrize(
    ("level_key", "level", "n_weeks", "obs_mode"),
    [
        ("L0", "L0", 1, "pattern_known"),
        ("L1", "L1", 1, "min"),
        ("L2_4", "L2", 4, "min"),
        ("L2_12", "L2", 12, "min"),
    ],
)
def test_env_config_for_merges_defaults(level_key, level, n_weeks, obs_mode) -> None:
    config = env_config_for(level_key)
    assert config.level == level
    assert config.n_weeks == n_weeks
    assert config.obs_mode == obs_mode
    assert config.B0 == 100_000
    assert config.weekly_income == 5_000


def test_env_config_builds_a_working_env() -> None:
    env = env_config_for("L2_4").to_env()
    assert env.level == "L2"
    assert env.n_weeks == 4
    assert env.weekly_income == 5_000
    env.reset()
    assert env.week_log == []


def test_unknown_level_key_raises() -> None:
    with pytest.raises(KeyError):
        env_config_for("L7")


def test_env_config_ignores_unknown_keys() -> None:
    config = EnvConfig.from_mapping({"level": "L1", "something_else": 3})
    assert config.level == "L1"


def test_eval_set_spec() -> None:
    spec = eval_set_spec("L1")
    assert spec["n_episodes"] >= 10_000
    assert spec["n_weeks"] == 1


def test_save_config_roundtrip(tmp_path) -> None:
    path = save_config({"level": "L1", "seed": 3, "nested": {"a": 1}}, tmp_path / "run.yaml")
    loaded = yaml.safe_load(path.read_text())
    assert loaded == {"level": "L1", "seed": 3, "nested": {"a": 1}}


def test_assumptions_are_documented() -> None:
    joined = " ".join(ASSUMPTIONS).lower()
    assert "stationary" in joined
    assert "modelling assumption" in joined
