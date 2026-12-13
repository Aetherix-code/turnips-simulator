"""Recurrent PPO transfer keeps the networks and starts from an empty LSTM."""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from turnip.agents.ppo import make_train_env
from turnip.agents.ppo_recurrent import build_recurrent_ppo
from turnip.agents.ppo_recurrent_curriculum import (
    load_for_transfer,
    lstm_state_is_zero,
    optimizer_matches,
    policy_matches,
    prepare_continuation,
)
from turnip.agents.selling_only import make_selling_env


class _FirstEpisodeStart(BaseCallback):
    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.flag: float | None = None

    def _on_step(self) -> bool:
        if self.flag is None:
            self.flag = float(self.locals["episode_starts"].reshape(-1)[0])
        return True


def test_load_keeps_weights_optimizer_and_counters_and_drops_lstm_state(tmp_path) -> None:
    seller_env = make_selling_env()
    seller = build_recurrent_ppo(seller_env, seed=42)
    seller.learn(total_timesteps=128, progress_bar=False)
    assert int(seller.num_timesteps) == 128
    assert int(seller._n_updates) > 0
    assert not lstm_state_is_zero(seller)
    assert any(key.startswith("lstm_actor") for key in seller.policy.state_dict())
    assert any(key.startswith("lstm_critic") for key in seller.policy.state_dict())

    path = tmp_path / "seller"
    seller.save(path)
    loaded = load_for_transfer(path, make_train_env())
    assert tuple(loaded.observation_space.shape) == (17,)
    assert int(loaded.action_space.n) == 5
    assert policy_matches(loaded, seller)
    assert optimizer_matches(loaded, seller)
    assert int(loaded.num_timesteps) == 128
    assert int(loaded._n_updates) == int(seller._n_updates)
    assert lstm_state_is_zero(loaded)
    assert loaded.rollout_buffer is not seller.rollout_buffer
    assert int(loaded.rollout_buffer.pos) == 0
    assert loaded._last_obs is None


def test_continuation_starts_from_a_reset_recurrent_state(tmp_path) -> None:
    seller = build_recurrent_ppo(make_selling_env(), seed=42)
    seller.learn(total_timesteps=128, progress_bar=False)
    path = tmp_path / "seller"
    seller.save(path)
    loaded = load_for_transfer(path, make_train_env())
    loaded._last_episode_starts = np.array([False])
    loaded._last_lstm_states.pi[0].fill_(1.0)
    updates = int(loaded._n_updates)
    prepare_continuation(loaded)
    assert int(loaded.num_timesteps) == 128
    assert int(loaded._n_updates) == updates
    assert bool(loaded._last_episode_starts.reshape(-1)[0]) is True
    assert lstm_state_is_zero(loaded)
    assert torch.count_nonzero(loaded._last_lstm_states.pi[0]).item() == 0

    callback = _FirstEpisodeStart()
    loaded.learn(
        total_timesteps=128,
        callback=callback,
        progress_bar=False,
        reset_num_timesteps=False,
    )
    assert callback.flag == 1.0
    assert int(loaded.num_timesteps) == 256
    assert int(loaded._n_updates) > updates
