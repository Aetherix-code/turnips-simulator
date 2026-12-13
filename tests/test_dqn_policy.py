"""DQN evaluation-adapter tests. No training."""

from __future__ import annotations

import numpy as np

from turnip.agents.dqn import DQNPolicy
from turnip.policy import Policy


class _SpyModel:
    """Records the arguments ``predict`` actually receives."""

    def __init__(self, action: int = 3) -> None:
        self.action = action
        self.calls: list[dict] = []

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        self.calls.append(
            {
                "observation": np.array(observation, copy=True),
                "state": state,
                "episode_start": episode_start,
                "deterministic": deterministic,
            }
        )
        return np.asarray(self.action), None


def test_dqn_policy_satisfies_the_protocol() -> None:
    policy = DQNPolicy(_SpyModel())
    assert isinstance(policy, Policy)
    assert policy.name == "dqn"


def test_dqn_policy_returns_a_legal_deterministic_action() -> None:
    model = _SpyModel(4)
    policy = DQNPolicy(model)
    obs = np.arange(41, dtype=np.float32)
    policy.reset({"privileged": {"week_prices": np.arange(12)}})
    action = policy.act(obs, {"privileged": {"week_prices": np.full(12, 999)}})
    assert action == 4
    assert action in range(5)
    assert isinstance(action, int)
    assert model.calls[0]["deterministic"] is True


def test_dqn_policy_does_not_pass_info_to_the_model() -> None:
    model = _SpyModel(1)
    policy = DQNPolicy(model)
    obs = np.zeros(41, dtype=np.float32)
    secret = np.arange(12, dtype=np.int64) + 50
    action = policy.act(obs, {"privileged": {"week_prices": secret}, "state": {"price": 123}})
    assert action == 1
    call = model.calls[0]
    assert call["state"] is None
    assert call["episode_start"] is None
    assert np.array_equal(call["observation"], obs)
    assert call["observation"].shape == (41,)
    assert secret.tolist() not in call["observation"].tolist()
