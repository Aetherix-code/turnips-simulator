"""The selling-only policy loads onto the unrestricted environment without a new initialization."""

from __future__ import annotations

import torch

from turnip.agents.curriculum import load_pretrained, optimizer_signature, policy_signature
from turnip.agents.ppo import build_ppo, make_train_env
from turnip.agents.selling_only import make_selling_env
from turnip.env import TurnipEnv
from turnip.selling_only import SellingOnlyEnv


def test_selling_only_and_unrestricted_spaces_match() -> None:
    seller = make_selling_env()
    original = make_train_env()
    assert isinstance(seller, SellingOnlyEnv)
    assert isinstance(original, TurnipEnv)
    assert seller.observation_space == original.observation_space
    assert seller.action_space == original.action_space
    assert seller.observation_space.shape == (17,)
    assert seller.action_space.n == 5


def test_loaded_seller_keeps_weights_optimizer_and_step_count(tmp_path) -> None:
    seller = build_ppo(make_selling_env(), seed=42, ent_coef=0.0)
    seller.learn(total_timesteps=128, progress_bar=False)
    path = tmp_path / "seller"
    seller.save(path)
    weights = {key: value.detach().cpu().clone() for key, value in seller.policy.state_dict().items()}
    optim = optimizer_signature(seller)
    steps = int(seller.num_timesteps)

    loaded = load_pretrained(path, make_train_env())
    assert loaded.observation_space.shape == (17,)
    assert loaded.action_space.n == 5
    assert loaded.seed == 42
    assert loaded.ent_coef == 0.0
    assert int(loaded.num_timesteps) == steps == 128
    assert policy_signature(loaded) == policy_signature(seller)
    for key, value in weights.items():
        assert torch.equal(loaded.policy.state_dict()[key].detach().cpu(), value)
    assert optim[0] > 0
    assert optimizer_signature(loaded) == optim
