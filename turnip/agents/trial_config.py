"""Serializable configuration for one direct-training trial.

The planned tuning experiments use one environment, CPU, and ``gamma=1.0``.
Curriculum training and the held-out test split are rejected.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from turnip.agents.hyperparams import (
    DQNHyperparams,
    PPOHyperparams,
    RecurrentPPOHyperparams,
)
from turnip.eval_sets import EvalSet, build_split_set

ALGORITHMS: tuple[str, ...] = ("dqn", "ppo", "ppo_recurrent")
LEVELS: tuple[str, ...] = ("L1", "L2")
TRIAL_STATUSES: tuple[str, ...] = ("pending", "running", "completed", "pruned", "failed")
TRAINING_MODE = "direct"
DEVICE = "cpu"
N_ENVS = 1
GAMMA = 1.0
VALIDATION_SPLIT = "validation"

_HYPERPARAMS = {
    "dqn": DQNHyperparams,
    "ppo": PPOHyperparams,
    "ppo_recurrent": RecurrentPPOHyperparams,
}


def require_validation_split(split: str) -> None:
    """Reject every split other than the validation stream."""
    if split == "test":
        raise ValueError("held-out test split cannot be used for trial evaluation")
    if split != VALIDATION_SPLIT:
        raise ValueError(f"trial evaluation split must be {VALIDATION_SPLIT!r}, got {split!r}")


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"trial_id must be a non-empty string, got {value!r}")
    if value in {".", ".."} or any(part in value for part in ("/", "\\", ":")):
        raise ValueError(f"trial_id must not contain a path separator, got {value!r}")
    return value


def _positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _milestones(value: Any, total_timesteps: int) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"milestones must be a sequence of integers, got {value!r}")
    points = tuple(value)
    if not points:
        raise ValueError("milestones must contain at least one evaluation point")
    converted: list[int] = []
    for point in points:
        converted.append(_positive_int("milestone", point))
    if converted != sorted(set(converted)):
        raise ValueError(f"milestones must be strictly increasing, got {converted}")
    if converted[-1] > total_timesteps:
        raise ValueError(
            "milestones must not exceed the declared training horizon, "
            f"got {converted[-1]} and total_timesteps={total_timesteps}"
        )
    return tuple(converted)


def effective_hyperparams(algorithm: str, mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge a partial mapping with that algorithm's historical defaults."""
    if algorithm not in _HYPERPARAMS:
        names = ", ".join(ALGORITHMS)
        raise ValueError(f"algorithm must be one of {names}, got {algorithm!r}")
    config = _HYPERPARAMS[algorithm].from_mapping(mapping)
    if config.gamma != GAMMA:
        raise ValueError(
            f"tuning trials keep gamma at {GAMMA}, got {config.gamma}"
        )
    return config.to_dict()


def hyperparams_object(algorithm: str, payload: Mapping[str, Any]):
    """Rebuild the validated object from a stored effective dictionary."""
    return _HYPERPARAMS[algorithm].from_mapping(payload)


@dataclass(frozen=True)
class TrialConfig:
    """One direct trial. The training horizon is fixed before ``learn`` starts."""

    algorithm: str
    level: str
    seed: int
    hyperparams: dict[str, Any]
    total_timesteps: int
    milestones: tuple[int, ...]
    n_validation_episodes: int
    validation_offset: int
    trial_id: str
    output_dir: Path
    training_mode: str = TRAINING_MODE
    n_envs: int = N_ENVS
    device: str = DEVICE
    gamma: float = GAMMA
    split: str = VALIDATION_SPLIT

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        object.__setattr__(self, "seed", _positive_int("seed", self.seed, minimum=0))
        total = _positive_int("total_timesteps", self.total_timesteps)
        object.__setattr__(self, "total_timesteps", total)
        object.__setattr__(self, "milestones", _milestones(self.milestones, total))
        object.__setattr__(
            self,
            "n_validation_episodes",
            _positive_int("n_validation_episodes", self.n_validation_episodes),
        )
        object.__setattr__(
            self,
            "validation_offset",
            _positive_int("validation_offset", self.validation_offset, minimum=0),
        )
        object.__setattr__(self, "trial_id", _identifier(self.trial_id))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.training_mode != TRAINING_MODE:
            raise ValueError(
                f"this runner only supports training_mode {TRAINING_MODE!r}, "
                f"got {self.training_mode!r}"
            )
        if self.n_envs != N_ENVS:
            raise ValueError(f"tuning trials use {N_ENVS} environment, got {self.n_envs}")
        if self.device != DEVICE:
            raise ValueError(f"tuning trials use device {DEVICE!r}, got {self.device!r}")
        if self.gamma != GAMMA:
            raise ValueError(f"tuning trials keep gamma at {GAMMA}, got {self.gamma}")
        require_validation_split(self.split)
        payload = self.hyperparams
        if not isinstance(payload, Mapping):
            raise TypeError("hyperparams must be a mapping of overrides or an effective dict")
        object.__setattr__(
            self, "hyperparams", effective_hyperparams(self.algorithm, dict(payload))
        )

    @property
    def declared_horizon(self) -> int:
        """The single ``learn`` call is this long. It is not extended later."""
        return self.total_timesteps

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "algorithm": self.algorithm,
            "level": self.level,
            "seed": self.seed,
            "training_mode": self.training_mode,
            "n_envs": self.n_envs,
            "device": self.device,
            "gamma": self.gamma,
            "split": self.split,
            "total_timesteps": self.total_timesteps,
            "declared_horizon": self.declared_horizon,
            "learn_calls": 1,
            "reset_num_timesteps": True,
            "milestones": list(self.milestones),
            "n_validation_episodes": self.n_validation_episodes,
            "validation_offset": self.validation_offset,
            "hyperparams": self.hyperparams,
            "output_dir": str(self.output_dir),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrialConfig:
        required = (
            "algorithm",
            "level",
            "seed",
            "hyperparams",
            "total_timesteps",
            "milestones",
            "n_validation_episodes",
            "validation_offset",
            "trial_id",
            "output_dir",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"trial configuration is missing {missing}")
        return cls(
            algorithm=payload["algorithm"],
            level=payload["level"],
            seed=payload["seed"],
            hyperparams=payload["hyperparams"],
            total_timesteps=payload["total_timesteps"],
            milestones=payload["milestones"],
            n_validation_episodes=payload["n_validation_episodes"],
            validation_offset=payload["validation_offset"],
            trial_id=payload["trial_id"],
            output_dir=payload["output_dir"],
            training_mode=payload.get("training_mode", TRAINING_MODE),
            n_envs=payload.get("n_envs", N_ENVS),
            device=payload.get("device", DEVICE),
            gamma=payload.get("gamma", GAMMA),
            split=payload.get("split", VALIDATION_SPLIT),
        )


def validation_slice(level: str, n_episodes: int, offset: int) -> EvalSet:
    """A deterministic slice of the validation stream.

    Episode ``offset`` of a longer validation set is episode 0 of this slice.
    The generator seed does not depend on the number of episodes, so the slice
    matches that prefix of ``build_split_set('validation', ...)``.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    count = _positive_int("n_validation_episodes", n_episodes)
    start = _positive_int("validation_offset", offset, minimum=0)
    require_validation_split(VALIDATION_SPLIT)
    n_weeks = 1 if level == "L1" else 4
    full = build_split_set(
        VALIDATION_SPLIT,
        level=level,
        n_weeks=n_weeks,
        n_episodes=start + count,
    )
    end = start + count
    return EvalSet(
        patterns=full.patterns[start:end],
        bases=full.bases[start:end],
        prices=full.prices[start:end],
        prev_patterns=full.prev_patterns[start:end],
        seed=full.seed,
        name=f"{full.name}_offset{start}_n{count}",
    )


def json_ready(value: Any) -> Any:
    """Convert trial records to strict JSON. Non-finite floats become null."""
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    """Write JSON and fsync the handle before it is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data
