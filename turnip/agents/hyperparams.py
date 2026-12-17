"""Validated hyperparameters for the DQN and PPO builders.

Defaults match the values those builders already pass to Stable-Baselines3.
A mapping overrides only the keys it contains. ``to_dict`` is JSON-compatible
so a later trial runner can store the effective configuration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, ClassVar

_PPO_ALGORITHM = "ppo"
_RECURRENT_ALGORITHM = "ppo_recurrent"
_DQN_ALGORITHM = "dqn"


def _reject_unknown(kind: str, mapping: Mapping[str, Any], known: set[str]) -> None:
    unknown = sorted(set(mapping) - known)
    if unknown:
        names = ", ".join(unknown)
        raise ValueError(f"unknown {kind} hyperparameter(s): {names}")


def _finite_float(
    name: str,
    value: Any,
    *,
    low: float | None = None,
    high: float | None = None,
    inclusive_low: bool = True,
    inclusive_high: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if low is not None:
        below = number < low if inclusive_low else number <= low
        if below:
            edge = "at least" if inclusive_low else "greater than"
            raise ValueError(f"{name} must be {edge} {low}, got {value!r}")
    if high is not None:
        above = number > high if inclusive_high else number >= high
        if above:
            edge = "at most" if inclusive_high else "less than"
            raise ValueError(f"{name} must be {edge} {high}, got {value!r}")
    return number


def _int(name: str, value: Any, *, minimum: int) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _bool(name: str, value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _net_arch(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"net_arch must be a sequence of positive integers, got {value!r}")
    widths = tuple(value)
    if not widths:
        raise ValueError("net_arch must contain at least one layer")
    converted: list[int] = []
    for width in widths:
        if type(width) is not int or width < 1:
            raise ValueError(f"net_arch widths must be positive integers, got {width!r}")
        converted.append(width)
    return tuple(converted)


@dataclass(frozen=True)
class PPOHyperparams:
    """Memoryless PPO settings. One environment, advantage normalization on."""

    algorithm: ClassVar[str] = _PPO_ALGORITHM
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    n_steps: int = 128
    batch_size: int = 64
    net_arch: tuple[int, ...] = (64, 64)
    ent_coef: float = 0.0
    n_epochs: int = 10
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "net_arch", _net_arch(self.net_arch))
        object.__setattr__(
            self,
            "learning_rate",
            _finite_float("learning_rate", self.learning_rate, low=0, inclusive_low=False),
        )
        object.__setattr__(self, "gamma", _finite_float("gamma", self.gamma, low=0, high=1))
        object.__setattr__(
            self, "gae_lambda", _finite_float("gae_lambda", self.gae_lambda, low=0, high=1)
        )
        object.__setattr__(self, "n_steps", _int("n_steps", self.n_steps, minimum=2))
        object.__setattr__(self, "batch_size", _int("batch_size", self.batch_size, minimum=2))
        object.__setattr__(self, "ent_coef", _finite_float("ent_coef", self.ent_coef, low=0))
        object.__setattr__(self, "n_epochs", _int("n_epochs", self.n_epochs, minimum=1))
        object.__setattr__(
            self,
            "clip_range",
            _finite_float("clip_range", self.clip_range, low=0, high=1, inclusive_low=False),
        )
        object.__setattr__(self, "vf_coef", _finite_float("vf_coef", self.vf_coef, low=0))
        object.__setattr__(
            self,
            "max_grad_norm",
            _finite_float("max_grad_norm", self.max_grad_norm, low=0, inclusive_low=False),
        )
        self.validate()

    def validate(self) -> None:
        """Reject a rollout that cannot be split into equal minibatches."""
        if self.n_steps % self.batch_size != 0:
            raise ValueError(
                "batch_size must be a factor of n_steps for one environment, "
                f"got batch_size={self.batch_size} and n_steps={self.n_steps}"
            )

    def with_overrides(self, **overrides: Any) -> PPOHyperparams:
        """Return a validated copy with only the named fields changed."""
        known = {item.name for item in fields(self)}
        _reject_unknown(self.algorithm, overrides, known)
        return replace(self, **overrides)

    def to_dict(self) -> dict[str, Any]:
        """Effective hyperparameters, including the algorithm name."""
        payload = asdict(self)
        payload["net_arch"] = list(self.net_arch)
        payload["algorithm"] = self.algorithm
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None = None) -> PPOHyperparams:
        """Build from a partial mapping. Missing keys keep this class's defaults."""
        if isinstance(mapping, cls):
            return mapping
        if mapping is None:
            return cls()
        if not isinstance(mapping, Mapping):
            raise TypeError(f"{cls.__name__} expects a mapping, got {type(mapping).__name__}")
        data = dict(mapping)
        tag = data.pop("algorithm", None)
        if tag is not None and tag != cls.algorithm:
            raise ValueError(f"algorithm {tag!r} does not match {cls.algorithm}")
        known = {item.name for item in fields(cls)}
        _reject_unknown(cls.algorithm, data, known)
        base = {item.name: item.default for item in fields(cls)}
        base.update(data)
        return cls(**base)

    def ppo_kwargs(self) -> dict[str, Any]:
        """Keyword arguments shared by memoryless and recurrent PPO."""
        return {
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "ent_coef": self.ent_coef,
            "n_epochs": self.n_epochs,
            "clip_range": self.clip_range,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "policy_kwargs": {"net_arch": list(self.net_arch)},
        }


@dataclass(frozen=True)
class RecurrentPPOHyperparams(PPOHyperparams):
    """PPO settings plus the LSTM. The default is a separate actor and critic LSTM."""

    algorithm: ClassVar[str] = _RECURRENT_ALGORITHM
    lstm_hidden_size: int = 64
    n_lstm_layers: int = 1
    shared_lstm: bool = False
    enable_critic_lstm: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "lstm_hidden_size", _int("lstm_hidden_size", self.lstm_hidden_size, minimum=1)
        )
        object.__setattr__(
            self, "n_lstm_layers", _int("n_lstm_layers", self.n_lstm_layers, minimum=1)
        )
        object.__setattr__(self, "shared_lstm", _bool("shared_lstm", self.shared_lstm))
        object.__setattr__(
            self, "enable_critic_lstm", _bool("enable_critic_lstm", self.enable_critic_lstm)
        )
        super().__post_init__()

    def validate(self) -> None:
        super().validate()
        if self.shared_lstm and self.enable_critic_lstm:
            raise ValueError(
                "shared_lstm and enable_critic_lstm cannot both be true; "
                "separate LSTMs use shared_lstm=False and enable_critic_lstm=True, "
                "and one shared LSTM uses shared_lstm=True and enable_critic_lstm=False"
            )

    def with_overrides(self, **overrides: Any) -> RecurrentPPOHyperparams:
        known = {item.name for item in fields(self)}
        _reject_unknown(self.algorithm, overrides, known)
        return replace(self, **overrides)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None = None) -> RecurrentPPOHyperparams:
        if isinstance(mapping, PPOHyperparams) and not isinstance(mapping, RecurrentPPOHyperparams):
            raise TypeError("memoryless PPOHyperparams cannot configure Recurrent PPO")
        config = super().from_mapping(mapping)
        if not isinstance(config, RecurrentPPOHyperparams):
            raise TypeError("expected a Recurrent PPO configuration")
        return config

    def ppo_kwargs(self) -> dict[str, Any]:
        kwargs = super().ppo_kwargs()
        kwargs["policy_kwargs"] = {
            "net_arch": list(self.net_arch),
            "lstm_hidden_size": self.lstm_hidden_size,
            "n_lstm_layers": self.n_lstm_layers,
            "shared_lstm": self.shared_lstm,
            "enable_critic_lstm": self.enable_critic_lstm,
        }
        return kwargs


@dataclass(frozen=True)
class DQNHyperparams:
    """Double DQN settings. The target uses the online network's greedy action."""

    algorithm: ClassVar[str] = _DQN_ALGORITHM
    learning_rate: float = 1e-4
    gamma: float = 1.0
    net_arch: tuple[int, ...] = (128, 128)
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    batch_size: int = 64
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    exploration_fraction: float = 0.3

    def __post_init__(self) -> None:
        object.__setattr__(self, "net_arch", _net_arch(self.net_arch))
        object.__setattr__(
            self,
            "learning_rate",
            _finite_float("learning_rate", self.learning_rate, low=0, inclusive_low=False),
        )
        object.__setattr__(self, "gamma", _finite_float("gamma", self.gamma, low=0, high=1))
        object.__setattr__(self, "buffer_size", _int("buffer_size", self.buffer_size, minimum=1))
        object.__setattr__(
            self, "learning_starts", _int("learning_starts", self.learning_starts, minimum=0)
        )
        object.__setattr__(self, "batch_size", _int("batch_size", self.batch_size, minimum=1))
        object.__setattr__(self, "train_freq", _int("train_freq", self.train_freq, minimum=1))
        object.__setattr__(
            self, "gradient_steps", _int("gradient_steps", self.gradient_steps, minimum=1)
        )
        object.__setattr__(
            self,
            "target_update_interval",
            _int("target_update_interval", self.target_update_interval, minimum=1),
        )
        object.__setattr__(
            self,
            "exploration_initial_eps",
            _finite_float("exploration_initial_eps", self.exploration_initial_eps, low=0, high=1),
        )
        object.__setattr__(
            self,
            "exploration_final_eps",
            _finite_float("exploration_final_eps", self.exploration_final_eps, low=0, high=1),
        )
        object.__setattr__(
            self,
            "exploration_fraction",
            _finite_float(
                "exploration_fraction",
                self.exploration_fraction,
                low=0,
                high=1,
                inclusive_low=False,
            ),
        )
        self.validate()

    def validate(self) -> None:
        if self.batch_size > self.buffer_size:
            raise ValueError(
                "batch_size cannot exceed buffer_size, "
                f"got batch_size={self.batch_size} and buffer_size={self.buffer_size}"
            )
        if self.learning_starts > self.buffer_size:
            raise ValueError(
                "learning_starts cannot exceed buffer_size, "
                f"got learning_starts={self.learning_starts} and buffer_size={self.buffer_size}"
            )
        if self.exploration_final_eps > self.exploration_initial_eps:
            raise ValueError(
                "exploration_final_eps cannot exceed exploration_initial_eps, "
                f"got {self.exploration_final_eps} and {self.exploration_initial_eps}"
            )

    def with_overrides(self, **overrides: Any) -> DQNHyperparams:
        known = {item.name for item in fields(self)}
        _reject_unknown(self.algorithm, overrides, known)
        return replace(self, **overrides)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["net_arch"] = list(self.net_arch)
        payload["algorithm"] = self.algorithm
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None = None) -> DQNHyperparams:
        if isinstance(mapping, cls):
            return mapping
        if mapping is None:
            return cls()
        if not isinstance(mapping, Mapping):
            raise TypeError(f"{cls.__name__} expects a mapping, got {type(mapping).__name__}")
        data = dict(mapping)
        tag = data.pop("algorithm", None)
        if tag is not None and tag != cls.algorithm:
            raise ValueError(f"algorithm {tag!r} does not match {cls.algorithm}")
        known = {item.name for item in fields(cls)}
        _reject_unknown(cls.algorithm, data, known)
        base = {item.name: item.default for item in fields(cls)}
        base.update(data)
        return cls(**base)

    def dqn_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``stable_baselines3.DQN``."""
        return {
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "batch_size": self.batch_size,
            "train_freq": self.train_freq,
            "gradient_steps": self.gradient_steps,
            "target_update_interval": self.target_update_interval,
            "exploration_initial_eps": self.exploration_initial_eps,
            "exploration_final_eps": self.exploration_final_eps,
            "exploration_fraction": self.exploration_fraction,
            "policy_kwargs": {"net_arch": list(self.net_arch)},
        }


def apply_ent_coef(
    config: PPOHyperparams,
    ent_coef: float | None,
    source: Mapping[str, Any] | PPOHyperparams | None,
) -> PPOHyperparams:
    """Apply the historical ``ent_coef`` argument without hiding a config conflict.

    ``None`` leaves the configuration unchanged. A mapping that omits
    ``ent_coef`` accepts the argument as a partial override. An explicit
    configuration value that differs from the argument is rejected.
    """
    if ent_coef is None:
        return config
    explicit = _explicit_ent_coef(source)
    if explicit is not None and explicit != ent_coef:
        raise ValueError(
            f"ent_coef argument {ent_coef} conflicts with hyperparams ent_coef {explicit}"
        )
    if explicit is not None:
        return config
    return config.with_overrides(ent_coef=ent_coef)


def _explicit_ent_coef(source: Mapping[str, Any] | PPOHyperparams | None) -> float | None:
    if source is None:
        return None
    if isinstance(source, PPOHyperparams):
        return source.ent_coef
    if isinstance(source, Mapping) and "ent_coef" in source:
        return _finite_float("ent_coef", source["ent_coef"], low=0)
    return None
