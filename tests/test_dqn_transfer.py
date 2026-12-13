"""DQN transfer keeps the networks and starts fine-tuning on a fresh stage."""

from __future__ import annotations

import torch

from turnip.agents.dqn import build_dqn, make_train_env
from turnip.agents.dqn_curriculum import (
    finetune_unrestricted,
    load_for_transfer,
    make_selling_env,
    optimizer_signature,
    scheduled_epsilon,
)
from turnip.selling_only import SellingOnlyEnv


def test_load_restores_online_network_target_network_and_optimizer(tmp_path) -> None:
    model = build_dqn(make_selling_env(), seed=42)
    model.learning_starts = 0
    model.learn(total_timesteps=8, progress_bar=False)
    assert int(model._n_updates) > 0
    assert int(model.replay_buffer.size()) == 8
    assert optimizer_signature(model)[0] > 0
    online = {key: value.detach().cpu().clone() for key, value in model.q_net.state_dict().items()}
    target = {
        key: value.detach().cpu().clone() for key, value in model.q_net_target.state_dict().items()
    }
    assert any(not torch.equal(online[key], target[key]) for key in online)

    path = tmp_path / "seller"
    model.save(path)
    loaded = load_for_transfer(path, make_train_env())
    assert isinstance(loaded.env.envs[0].unwrapped, type(make_train_env()))
    assert loaded.observation_space.shape == (41,)
    assert loaded.action_space.n == 5
    assert int(loaded.replay_buffer.size()) == 0
    assert int(loaded.num_timesteps) == 8
    for key, value in online.items():
        assert torch.equal(loaded.q_net.state_dict()[key].detach().cpu(), value)
    for key, value in target.items():
        assert torch.equal(loaded.q_net_target.state_dict()[key].detach().cpu(), value)
    assert optimizer_signature(loaded) == optimizer_signature(model)


def test_finetune_uses_a_fresh_buffer_and_restarts_the_step_counter(tmp_path) -> None:
    model = build_dqn(make_selling_env(), seed=42)
    model.learn(total_timesteps=8, progress_bar=False)
    assert int(model._n_updates) == 0
    path = tmp_path / "seller"
    model.save(path)
    loaded = load_for_transfer(path, make_train_env())
    loaded.replay_buffer.pos = 7
    updates = int(loaded._n_updates)
    finetune_unrestricted(loaded, 4)
    assert int(loaded.num_timesteps) == 4
    assert int(loaded.replay_buffer.size()) == 4
    assert int(loaded._n_updates) == updates
    assert loaded.learning_starts == 1000


def test_epsilon_restarts_with_the_stage_fraction() -> None:
    model = build_dqn(make_train_env(), seed=42)
    assert model.exploration_fraction == 0.3
    assert scheduled_epsilon(model, 0.0) == 1.0
    assert scheduled_epsilon(model, 0.5) == model.exploration_final_eps
    decaying = scheduled_epsilon(model, 0.15)
    assert model.exploration_final_eps < decaying < model.exploration_initial_eps


def test_hist_selling_and_unrestricted_spaces_match() -> None:
    seller = make_selling_env()
    original = make_train_env()
    assert isinstance(seller, SellingOnlyEnv)
    assert seller.observation_space == original.observation_space
    assert seller.action_space == original.action_space
    assert seller.observation_space.shape == (41,)
    assert seller.action_space.n == 5
