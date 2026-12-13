"""PPO evaluation-adapter tests. No training."""

from __future__ import annotations

import numpy as np

from turnip.agents.ppo import PPOPolicy, due_milestones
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


def test_ppo_policy_satisfies_the_protocol() -> None:
    policy = PPOPolicy(_SpyModel())
    assert isinstance(policy, Policy)
    assert policy.name == "ppo"


def test_ppo_policy_returns_a_legal_deterministic_action() -> None:
    model = _SpyModel(4)
    policy = PPOPolicy(model)
    obs = np.arange(17, dtype=np.float32)
    policy.reset({"privileged": {"week_prices": np.arange(12)}})
    action = policy.act(obs, {"privileged": {"week_prices": np.full(12, 999)}})
    assert action == 4
    assert action in range(5)
    assert isinstance(action, int)
    assert model.calls[0]["deterministic"] is True


def test_ppo_policy_does_not_pass_info_to_the_model() -> None:
    model = _SpyModel(1)
    policy = PPOPolicy(model)
    obs = np.zeros(17, dtype=np.float32)
    secret = np.arange(12, dtype=np.int64) + 50
    action = policy.act(obs, {"privileged": {"week_prices": secret}, "state": {"price": 123}})
    assert action == 1
    call = model.calls[0]
    assert call["state"] is None
    assert call["episode_start"] is None
    assert np.array_equal(call["observation"], obs)
    assert call["observation"].shape == (17,)
    assert secret.tolist() not in call["observation"].tolist()


def test_checkpoint_is_reported_once_actual_steps_pass_the_target() -> None:
    done: set[int] = set()
    assert due_milestones(0, [10_000, 25_000], done) == []
    assert due_milestones(9_984, [10_000, 25_000], done) == []
    first = due_milestones(10_112, [10_000, 25_000], done)
    assert first == [10_000]
    done.update(first)
    assert due_milestones(10_112, [10_000, 25_000], done) == []
    assert due_milestones(25_088, [10_000, 25_000], done) == [25_000]
