"""The policy interface shared by the baselines now and the RL agents later.

A policy is a tiny object with two methods:

``reset(info)``
    Called once after ``env.reset()``; receives the first ``info`` dict.
``act(obs, info)``
    Returns the action index (``0..4``) for the current decision point.

``info["state"]`` holds the public state (phase, price, base, inventory, money,
history). ``info["privileged"]`` holds information no agent may use; only the
hindsight upper bound reads it, on purpose.

The RL agents (Phase 2) implement this protocol with a thin wrapper around an
SB3 model:

```python
class SB3Policy:
    name = "ppo"
    def __init__(self, model):
        self.model = model

    def reset(self, info):
        self._obs = None

    def act(self, obs, info):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)
```
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Policy(Protocol):
    """Something that maps an observation to an action index."""

    name: str

    def reset(self, info: Mapping[str, object]) -> None:
        """Prepare for a new episode."""

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Choose an action (``0..4``) for the current decision point."""


PolicyFactory = Callable[[], Policy]
"""A zero-argument callable returning a fresh policy (one per episode)."""


def state_of(info: Mapping[str, object]) -> Mapping[str, object]:
    """Typed access to ``info["state"]`` (the public state of the env)."""
    state = info.get("state")
    if not isinstance(state, Mapping):  # pragma: no cover - defensive
        raise KeyError("info['state'] is missing; was the env created by TurnipEnv?")
    return state


def privileged_of(info: Mapping[str, object]) -> Mapping[str, object]:
    """Typed access to ``info["privileged"]`` — cheating baselines only."""
    priv = info.get("privileged")
    if not isinstance(priv, Mapping):  # pragma: no cover - defensive
        raise KeyError("info['privileged'] is missing")
    return priv
