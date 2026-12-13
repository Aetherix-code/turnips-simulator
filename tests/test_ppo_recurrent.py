"""Recurrent PPO adapter tests. Training is not required."""

from __future__ import annotations

import numpy as np

from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.env import TurnipEnv
from turnip.policy import Policy
from turnip.price_generator import Week


class _SpyModel:
    """Records recurrent predict arguments and returns a new state token."""

    def __init__(self, action: int = 3) -> None:
        self.action = action
        self.calls: list[dict] = []

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        self.calls.append(
            {
                "observation": np.array(observation, copy=True),
                "state": state,
                "episode_start": None if episode_start is None else np.array(episode_start, copy=True),
                "deterministic": deterministic,
            }
        )
        return np.asarray(self.action), ("state", len(self.calls))


def test_recurrent_policy_satisfies_the_protocol() -> None:
    policy = RecurrentPPOPolicy(_SpyModel())
    assert isinstance(policy, Policy)
    assert policy.name == "ppo_recurrent"


def test_recurrent_policy_returns_a_legal_deterministic_action() -> None:
    model = _SpyModel(4)
    policy = RecurrentPPOPolicy(model)
    obs = np.arange(17, dtype=np.float32)
    policy.reset({"privileged": {"week_prices": np.arange(12)}})
    action = policy.act(obs, {"privileged": {"week_prices": np.full(12, 999)}})
    assert action == 4
    assert action in range(5)
    assert isinstance(action, int)
    assert model.calls[0]["deterministic"] is True


def test_recurrent_policy_does_not_pass_info_to_the_model() -> None:
    model = _SpyModel(1)
    policy = RecurrentPPOPolicy(model)
    obs = np.zeros(17, dtype=np.float32)
    secret = np.arange(12, dtype=np.int64) + 50
    policy.reset({"privileged": {"week_prices": secret}})
    action = policy.act(obs, {"privileged": {"week_prices": secret}, "state": {"price": 123}})
    assert action == 1
    call = model.calls[0]
    assert np.array_equal(call["observation"], obs)
    assert call["observation"].shape == (17,)
    assert secret.tolist() not in call["observation"].tolist()
    assert call["state"] is None


def test_recurrent_state_is_carried_and_episode_start_is_only_first() -> None:
    model = _SpyModel(0)
    policy = RecurrentPPOPolicy(model)
    obs = np.zeros(17, dtype=np.float32)
    policy.reset({})
    policy.act(obs, {})
    policy.act(obs, {})
    assert model.calls[0]["episode_start"].tolist() == [True]
    assert model.calls[0]["state"] is None
    assert model.calls[1]["episode_start"].tolist() == [False]
    assert model.calls[1]["state"] == ("state", 1)


def test_recurrent_state_resets_between_episodes() -> None:
    model = _SpyModel(2)
    policy = RecurrentPPOPolicy(model)
    obs = np.zeros(17, dtype=np.float32)
    policy.reset({})
    policy.act(obs, {})
    policy.act(obs, {})
    policy.reset({})
    policy.act(obs, {})
    assert model.calls[2]["state"] is None
    assert model.calls[2]["episode_start"].tolist() == [True]


def test_l2_week_boundary_keeps_the_recurrent_state() -> None:
    env = TurnipEnv(
        level="L2",
        n_weeks=2,
        obs_mode="min",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )
    model = _SpyModel(0)
    policy = RecurrentPPOPolicy(model)
    obs, info = env.reset()
    policy.reset(info)
    phases: list[int] = []
    weeks: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        phases.append(int(info["state"]["phase"]))
        weeks.append(int(info["state"]["week_index"]))
        action = policy.act(obs, info)
        obs, _reward, terminated, truncated, info = env.step(action)
    assert len(model.calls) == 26
    assert phases[0] == 0 and weeks[0] == 0
    assert phases[13] == 0 and weeks[13] == 1
    assert model.calls[0]["episode_start"].tolist() == [True]
    assert model.calls[13]["episode_start"].tolist() == [False]
    assert model.calls[13]["state"] == ("state", 13)
    assert all(call["episode_start"].tolist() == [False] for call in model.calls[1:])


def test_save_load_repeats_the_action_sequence_from_a_reset_state(tmp_path) -> None:
    env = TurnipEnv(
        level="L1",
        n_weeks=1,
        obs_mode="min",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )
    model = build_recurrent_ppo(env, seed=42)
    assert tuple(model.observation_space.shape) == (17,)
    assert int(model.action_space.n) == 5
    trace: list[dict] = []
    week = Week(pattern=1, base=100, prices=np.full(12, 90, dtype=np.int64))
    first = _run(env, model, [week], trace)
    assert trace[1]["in_state"] is not None
    assert not np.allclose(trace[1]["in_state"][0], 0.0)
    assert "predict" not in model.__dict__
    path = tmp_path / "recurrent"
    save_recurrent_ppo(model, path)
    loaded = load_recurrent_ppo(path)
    assert "predict" not in loaded.__dict__
    assert loaded.predict.__self__ is loaded
    assert _run(env, loaded, [week]) == first


def _run(env: TurnipEnv, model, weeks: list[Week], trace: list | None = None) -> list[int]:
    obs, info = env.reset(options={"weeks": weeks})
    policy = RecurrentPPOPolicy(model, trace=trace)
    policy.reset(info)
    actions: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        actions.append(policy.act(obs, info))
        obs, _reward, terminated, truncated, info = env.step(actions[-1])
    return actions
