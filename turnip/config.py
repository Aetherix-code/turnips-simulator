"""Configuration loading, and saving a run's configuration next to its results.

The YAML files in ``configs/`` are the single source of truth for parameters;
no magic numbers in the code (spec section 4.2).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from turnip.env import BeliefProvider, TurnipEnv

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "env.yaml"

ASSUMPTIONS: tuple[str, ...] = (
    "Stationary environment: the transition matrix and the price formulas do not change over time.",
    "The generator follows the decoded game code (Ninji/Treeki); it is a modelling assumption, "
    "not a guarantee that matches every retail copy of the game.",
    "The in-game rule 'the first ever purchase forces pattern 3' is not simulated.",
    "No inventory limit, no fees, and a single player (no selling to other players).",
)


@dataclass(frozen=True)
class EnvConfig:
    """The parameters of one :class:`turnip.env.TurnipEnv` setup."""

    level: str = "L1"
    n_weeks: int = 1
    B0: int = 100_000
    weekly_income: int | None = None
    obs_mode: str | None = None
    risk_mode: str = "neutral"
    auto_liquidate_last_slot: bool = False
    reward_scale: float | None = None

    def to_env(
        self,
        *,
        seed: int | None = None,
        belief_provider: BeliefProvider | None = None,
    ) -> TurnipEnv:
        """Instantiate the environment described by this config."""
        return TurnipEnv(
            level=self.level,
            n_weeks=self.n_weeks,
            B0=self.B0,
            weekly_income=self.weekly_income,
            obs_mode=self.obs_mode,
            risk_mode=self.risk_mode,
            auto_liquidate_last_slot=self.auto_liquidate_last_slot,
            reward_scale=self.reward_scale,
            seed=seed,
            belief_provider=belief_provider,
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (for saving the config next to the results)."""
        return asdict(self)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> EnvConfig:
        """Build a config from a mapping, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in mapping.items() if k in known})


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a YAML file from ``configs/`` (or an absolute path)."""
    path = Path(path)
    if not path.is_absolute():
        candidate = CONFIG_DIR / path
        path = candidate if candidate.exists() else Path.cwd() / path
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def env_config_for(level_key: str, path: str | Path = DEFAULT_CONFIG_PATH) -> EnvConfig:
    """Merge ``defaults`` with the requested entry of ``levels``.

    ``level_key`` is a key of the ``levels`` mapping in ``configs/env.yaml``
    (``L0``, ``L1``, ``L2_4``, ``L2_12``).
    """
    config = load_config(path)
    defaults = dict(config.get("defaults", {}))
    levels = config.get("levels", {})
    if level_key not in levels:
        raise KeyError(f"level {level_key!r} not found; available: {sorted(levels)}")
    merged = {**defaults, **levels[level_key]}
    return EnvConfig.from_mapping(merged)


def eval_set_spec(level_key: str, path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, int]:
    """``{"n_episodes": ..., "n_weeks": ...}`` for an eval-set name in the config."""
    config = load_config(path)
    specs = config.get("eval_sets", {})
    if level_key not in specs:
        raise KeyError(f"eval set {level_key!r} not found; available: {sorted(specs)}")
    return {k: int(v) for k, v in specs[level_key].items()}


def save_config(mapping: Mapping[str, Any], path: str | Path) -> Path:
    """Write a run's configuration next to its results (spec section 4.2)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(mapping), handle, sort_keys=False)
    return path
