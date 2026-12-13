"""Recurrent predict must stay bound to the model that owns the current policy."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sb3_contrib import RecurrentPPO

from turnip.agents.ppo import make_train_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    build_recurrent_ppo,
    load_recurrent_ppo,
    predict_current_policy,
    release_shadowed_predict,
    save_recurrent_ppo,
)
from turnip.agents.ppo_recurrent_curriculum import (
    load_for_transfer,
    optimizer_matches,
    policy_matches,
)
from turnip.agents.selling_only import make_selling_env
from turnip.env import TurnipEnv


def _env() -> TurnipEnv:
    return TurnipEnv(
        level="L1",
        n_weeks=1,
        obs_mode="min",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )


def _force_action(model, action: int) -> None:
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
        model.policy.action_net.bias[action] = 100.0


def _sunday_action(model, env: TurnipEnv) -> int:
    obs, info = env.reset()
    policy = RecurrentPPOPolicy(model)
    policy.reset(info)
    return int(policy.act(obs, info))


def test_recurrent_state_verification_does_not_shadow_predict() -> None:
    env = TurnipEnv(
        level="L2",
        n_weeks=4,
        obs_mode="min",
        risk_mode="neutral",
        auto_liquidate_last_slot=False,
    )
    model = build_recurrent_ppo(env, seed=42)
    assert_predict_integrity(model)
    trace: list[dict] = []
    obs, info = env.reset()
    policy = RecurrentPPOPolicy(model, trace=trace)
    policy.reset(info)
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs, info)
        obs, _reward, terminated, truncated, info = env.step(action)
    obs, info = env.reset()
    policy.reset(info)
    policy.act(obs, info)
    assert len(trace) == 53
    assert bool(trace[0]["episode_start"][0]) is True
    assert trace[0]["in_state"] is None
    assert all(bool(call["episode_start"][0]) is False for call in trace[1:52])
    for index in (13, 26, 39):
        assert trace[index]["in_state"] is not None
        assert np.array_equal(trace[index]["in_state"][0], trace[index - 1]["out_state"][0])
        assert not np.allclose(trace[index]["in_state"][0], 0.0)
    assert bool(trace[-1]["episode_start"][0]) is True
    assert trace[-1]["in_state"] is None
    assert "predict" not in model.__dict__
    assert model.predict.__self__ is model


def test_save_refuses_a_shadowed_predict_and_load_uses_current_weights(tmp_path) -> None:
    env = _env()
    model = build_recurrent_ppo(env, seed=42)
    _force_action(model, 4)
    model.predict = model.predict
    path = tmp_path / "shadowed"
    with pytest.raises(RuntimeError, match="stored on the instance"):
        save_recurrent_ppo(model, path)
    model.save(path)
    loaded = RecurrentPPO.load(path, device="cpu")
    assert loaded.predict.__self__ is not loaded
    _force_action(loaded, 2)
    obs, _info = env.reset()
    stale = int(np.asarray(loaded.predict(obs, deterministic=True)[0]).reshape(-1)[0])
    assert stale == 4
    repaired = load_recurrent_ppo(path)
    assert "predict" not in repaired.__dict__
    assert repaired.predict.__self__ is repaired
    assert _sunday_action(repaired, env) == 4
    _force_action(repaired, 2)
    assert _sunday_action(repaired, env) == 2


def test_evaluation_refuses_a_frozen_seller_and_follows_current_weights() -> None:
    seller = build_recurrent_ppo(_env(), seed=1)
    current = build_recurrent_ppo(_env(), seed=2)
    _force_action(seller, 0)
    _force_action(current, 4)
    current.predict = seller.predict
    with pytest.raises(RuntimeError, match="stored on the instance"):
        RecurrentPPOPolicy(current)
    assert release_shadowed_predict(current) is True
    env = _env()
    assert _sunday_action(current, env) == 4
    _force_action(seller, 3)
    assert _sunday_action(current, env) == 4
    _force_action(current, 1)
    assert _sunday_action(current, env) == 1
    action, _state = predict_current_policy(
        current,
        env.reset()[0],
        state=None,
        episode_start=np.array([True]),
        deterministic=True,
    )
    assert int(np.asarray(action).reshape(-1)[0]) == 1


def test_untrained_transfer_keeps_weights_optimizer_and_a_clean_predict(tmp_path) -> None:
    seller = build_recurrent_ppo(make_selling_env(), seed=42)
    path = tmp_path / "seller"
    save_recurrent_ppo(seller, path)
    loaded = load_for_transfer(path, make_train_env())
    assert policy_matches(loaded, seller)
    assert optimizer_matches(loaded, seller)
    assert int(loaded.num_timesteps) == int(seller.num_timesteps)
    assert int(loaded._n_updates) == int(seller._n_updates)
    assert "predict" not in loaded.__dict__
    assert loaded.predict.__self__ is loaded
