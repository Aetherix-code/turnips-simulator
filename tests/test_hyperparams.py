"""Configurable builders. Models are constructed and not trained."""

from __future__ import annotations

import json

import pytest
from torch import nn

from turnip.agents.dqn import build_dqn
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.hyperparams import (
    DQNHyperparams,
    PPOHyperparams,
    RecurrentPPOHyperparams,
)
from turnip.agents.ppo import build_ppo
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    assert_predict_integrity,
    build_recurrent_ppo,
    load_recurrent_ppo,
    save_recurrent_ppo,
)
from turnip.selling_only import SellingOnlyEnv

PPO_DEFAULTS = {
    "learning_rate": 3e-4,
    "gamma": 1.0,
    "gae_lambda": 0.95,
    "n_steps": 128,
    "batch_size": 64,
    "net_arch": [64, 64],
    "ent_coef": 0.0,
    "n_epochs": 10,
    "clip_range": 0.2,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
DQN_DEFAULTS = {
    "learning_rate": 1e-4,
    "gamma": 1.0,
    "net_arch": [128, 128],
    "buffer_size": 50_000,
    "learning_starts": 1_000,
    "batch_size": 64,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 1_000,
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.05,
    "exploration_fraction": 0.3,
}
RECURRENT_DEFAULTS = {
    **PPO_DEFAULTS,
    "lstm_hidden_size": 64,
    "n_lstm_layers": 1,
    "shared_lstm": False,
    "enable_critic_lstm": True,
}


def _constant(value) -> float:
    if callable(value):
        return float(value(1.0))
    return float(value)


def _widths(sequential) -> list[int]:
    return [layer.out_features for layer in sequential if isinstance(layer, nn.Linear)]


def _train_freq(model) -> int:
    freq = model.train_freq
    return int(freq.frequency if hasattr(freq, "frequency") else freq)


def _assert_ppo(model, expected: dict) -> None:
    assert _constant(model.learning_rate) == expected["learning_rate"]
    assert model.gamma == expected["gamma"]
    assert model.gae_lambda == expected["gae_lambda"]
    assert model.n_steps == expected["n_steps"]
    assert model.batch_size == expected["batch_size"]
    assert model.ent_coef == expected["ent_coef"]
    assert model.n_epochs == expected["n_epochs"]
    assert _constant(model.clip_range) == expected["clip_range"]
    assert model.vf_coef == expected["vf_coef"]
    assert model.max_grad_norm == expected["max_grad_norm"]
    assert list(model.policy_kwargs["net_arch"]) == expected["net_arch"]
    assert _widths(model.policy.mlp_extractor.policy_net) == expected["net_arch"]
    assert _widths(model.policy.mlp_extractor.value_net) == expected["net_arch"]
    assert model.action_space.n == 5
    assert str(model.device) == "cpu"
    assert model.n_envs == 1


def _assert_dqn(model, expected: dict) -> None:
    assert _constant(model.learning_rate) == expected["learning_rate"]
    assert model.gamma == expected["gamma"]
    assert list(model.policy.net_arch) == expected["net_arch"]
    assert _widths(model.q_net.q_net) == [*expected["net_arch"], model.action_space.n]
    assert model.buffer_size == expected["buffer_size"]
    assert model.learning_starts == expected["learning_starts"]
    assert model.batch_size == expected["batch_size"]
    assert _train_freq(model) == expected["train_freq"]
    assert model.gradient_steps == expected["gradient_steps"]
    assert model.target_update_interval == expected["target_update_interval"]
    assert model.exploration_initial_eps == expected["exploration_initial_eps"]
    assert model.exploration_final_eps == expected["exploration_final_eps"]
    assert model.exploration_fraction == expected["exploration_fraction"]
    assert model.action_space.n == 5
    assert str(model.device) == "cpu"


def _assert_recurrent(model, expected: dict) -> None:
    _assert_ppo(model, expected)
    assert model.policy.lstm_actor.hidden_size == expected["lstm_hidden_size"]
    assert model.policy.lstm_actor.num_layers == expected["n_lstm_layers"]
    assert model.policy.shared_lstm is expected["shared_lstm"]
    assert model.policy.enable_critic_lstm is expected["enable_critic_lstm"]
    assert (model.policy.lstm_critic is not None) is expected["enable_critic_lstm"]
    assert_predict_integrity(model)
    assert "predict" not in model.__dict__


def test_default_configurations_round_trip_and_match_historical_values() -> None:
    ppo = PPOHyperparams()
    dqn = DQNHyperparams()
    recurrent = RecurrentPPOHyperparams()
    assert ppo.to_dict() == {"algorithm": "ppo", **PPO_DEFAULTS}
    assert dqn.to_dict() == {"algorithm": "dqn", **DQN_DEFAULTS}
    assert recurrent.to_dict() == {"algorithm": "ppo_recurrent", **RECURRENT_DEFAULTS}
    for config in (ppo, dqn, recurrent):
        restored = json.loads(json.dumps(config.to_dict()))
        assert type(config).from_mapping(restored) == config
        assert type(config).from_mapping(restored).to_dict() == config.to_dict()


def test_partial_override_keeps_every_unspecified_default() -> None:
    ppo = PPOHyperparams.from_mapping({"learning_rate": 1e-4})
    assert ppo.learning_rate == 1e-4
    assert ppo.to_dict()["n_steps"] == 128
    assert ppo.to_dict()["ent_coef"] == 0.0
    dqn = DQNHyperparams().with_overrides(exploration_fraction=0.5)
    assert dqn.exploration_fraction == 0.5
    assert dqn.buffer_size == 50_000
    assert dqn.net_arch == (128, 128)
    recurrent = RecurrentPPOHyperparams.from_mapping({"lstm_hidden_size": 32})
    assert recurrent.lstm_hidden_size == 32
    assert recurrent.shared_lstm is False
    assert recurrent.enable_critic_lstm is True
    assert recurrent.ent_coef == 0.0


@pytest.mark.parametrize(
    ("factory", "payload", "match"),
    [
        (PPOHyperparams.from_mapping, {"batch_size": 3}, "batch_size"),
        (PPOHyperparams.from_mapping, {"n_steps": True}, "n_steps"),
        (PPOHyperparams.from_mapping, {"learning_rate": 0}, "learning_rate"),
        (PPOHyperparams.from_mapping, {"gamma": 1.1}, "gamma"),
        (PPOHyperparams.from_mapping, {"net_arch": []}, "net_arch"),
        (PPOHyperparams.from_mapping, {"not_a_parameter": 1}, "unknown"),
        (PPOHyperparams.from_mapping, {"algorithm": "dqn"}, "algorithm"),
        (DQNHyperparams.from_mapping, {"buffer_size": 8, "batch_size": 64}, "batch_size"),
        (
            DQNHyperparams.from_mapping,
            {"exploration_initial_eps": 0.2, "exploration_final_eps": 0.5},
            "exploration_final_eps",
        ),
        (DQNHyperparams.from_mapping, {"exploration_fraction": 0}, "exploration_fraction"),
        (DQNHyperparams.from_mapping, {"gradient_steps": -1}, "gradient_steps"),
        (
            RecurrentPPOHyperparams.from_mapping,
            {"shared_lstm": True, "enable_critic_lstm": True},
            "shared_lstm",
        ),
        (RecurrentPPOHyperparams.from_mapping, {"n_lstm_layers": 0}, "n_lstm_layers"),
        (RecurrentPPOHyperparams.from_mapping, {"shared_lstm": "yes"}, "shared_lstm"),
    ],
)
def test_invalid_configurations_are_rejected(factory, payload, match) -> None:
    with pytest.raises(ValueError, match=match):
        factory(payload)


def test_default_builders_reproduce_the_effective_hyperparameters() -> None:
    _assert_ppo(build_ppo(make_ppo_env("L1"), seed=42), PPO_DEFAULTS)
    _assert_ppo(build_ppo(make_ppo_env("L1"), seed=42, ent_coef=0.0), PPO_DEFAULTS)
    _assert_dqn(build_dqn(make_dqn_env("L1"), seed=42), DQN_DEFAULTS)
    _assert_recurrent(build_recurrent_ppo(make_ppo_env("L1"), seed=42), RECURRENT_DEFAULTS)


@pytest.mark.parametrize(
    ("level", "ppo_dim", "dqn_dim"),
    [("L1", 17, 41), ("L2", 18, 54)],
)
def test_default_models_match_l1_and_l2_spaces(level, ppo_dim, dqn_dim) -> None:
    ppo_env = make_ppo_env(level)
    dqn_env = make_dqn_env(level)
    ppo = build_ppo(ppo_env, seed=42, ent_coef=0.0)
    dqn = build_dqn(dqn_env, seed=42)
    recurrent = build_recurrent_ppo(ppo_env, seed=42)
    assert tuple(ppo.observation_space.shape) == (ppo_dim,)
    assert tuple(dqn.observation_space.shape) == (dqn_dim,)
    assert tuple(recurrent.observation_space.shape) == (ppo_dim,)
    for model in (ppo, dqn, recurrent):
        assert model.action_space.n == 5


@pytest.mark.parametrize("level", ["L1", "L2"])
def test_builders_accept_the_selling_only_environment(level) -> None:
    ppo_env = SellingOnlyEnv(make_ppo_env(level))
    dqn_env = SellingOnlyEnv(make_dqn_env(level))
    ppo = build_ppo(ppo_env, seed=42, ent_coef=0.0)
    dqn = build_dqn(dqn_env, seed=42)
    recurrent = build_recurrent_ppo(ppo_env, seed=42)
    assert tuple(ppo.observation_space.shape) == tuple(ppo_env.observation_space.shape)
    assert tuple(dqn.observation_space.shape) == tuple(dqn_env.observation_space.shape)
    assert tuple(recurrent.observation_space.shape) == tuple(ppo_env.observation_space.shape)
    assert_predict_integrity(recurrent)


def test_explicit_overrides_reach_the_model_objects() -> None:
    ppo_expected = {
        **PPO_DEFAULTS,
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "gae_lambda": 0.9,
        "n_steps": 64,
        "batch_size": 32,
        "net_arch": [32, 32],
        "ent_coef": 0.01,
        "n_epochs": 4,
        "clip_range": 0.1,
        "vf_coef": 0.3,
        "max_grad_norm": 1.0,
    }
    ppo = build_ppo(
        make_ppo_env(),
        seed=7,
        ent_coef=0.01,
        hyperparams={key: value for key, value in ppo_expected.items() if key != "ent_coef"},
    )
    _assert_ppo(ppo, ppo_expected)

    dqn_expected = {
        **DQN_DEFAULTS,
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "net_arch": [32],
        "buffer_size": 128,
        "learning_starts": 8,
        "batch_size": 8,
        "train_freq": 1,
        "gradient_steps": 2,
        "target_update_interval": 20,
        "exploration_initial_eps": 0.8,
        "exploration_final_eps": 0.1,
        "exploration_fraction": 0.5,
    }
    _assert_dqn(build_dqn(make_dqn_env(), seed=7, hyperparams=dqn_expected), dqn_expected)

    recurrent_expected = {
        **RECURRENT_DEFAULTS,
        "ent_coef": 0.02,
        "net_arch": [32],
        "lstm_hidden_size": 32,
        "n_lstm_layers": 2,
    }
    recurrent = build_recurrent_ppo(
        make_ppo_env(),
        seed=7,
        hyperparams=RecurrentPPOHyperparams.from_mapping(recurrent_expected),
    )
    _assert_recurrent(recurrent, recurrent_expected)

    shared = build_recurrent_ppo(
        make_ppo_env(),
        seed=7,
        hyperparams={"shared_lstm": True, "enable_critic_lstm": False, "lstm_hidden_size": 16},
    )
    assert shared.policy.shared_lstm is True
    assert shared.policy.enable_critic_lstm is False
    assert shared.policy.lstm_critic is None
    assert shared.policy.lstm_actor.hidden_size == 16
    assert_predict_integrity(shared)


def test_existing_ent_coef_callers_and_config_conflicts() -> None:
    model = build_ppo(make_ppo_env(), seed=42, ent_coef=0.03)
    assert model.ent_coef == 0.03
    assert model.n_steps == 128
    overridden = build_ppo(
        make_ppo_env(),
        seed=42,
        ent_coef=0.03,
        hyperparams={"n_epochs": 4},
    )
    assert overridden.ent_coef == 0.03
    assert overridden.n_epochs == 4
    with pytest.raises(ValueError, match="ent_coef"):
        build_ppo(make_ppo_env(), hyperparams={"ent_coef": 0.05}, ent_coef=0.01)
    with pytest.raises(TypeError, match="Recurrent"):
        build_ppo(make_ppo_env(), hyperparams=RecurrentPPOHyperparams())
    with pytest.raises(TypeError, match="memoryless"):
        build_recurrent_ppo(make_ppo_env(), hyperparams=PPOHyperparams())


def test_recurrent_override_keeps_predict_integrity(tmp_path) -> None:
    env = make_ppo_env()
    model = build_recurrent_ppo(env, seed=3, hyperparams={"lstm_hidden_size": 16})
    assert_predict_integrity(model)
    path = tmp_path / "recurrent_override"
    save_recurrent_ppo(model, path)
    loaded = load_recurrent_ppo(path, env=env)
    assert_predict_integrity(loaded)
    assert loaded.policy.lstm_actor.hidden_size == 16
    assert loaded.policy.shared_lstm is False
    assert loaded.policy.enable_critic_lstm is True
    assert "predict" not in loaded.__dict__
