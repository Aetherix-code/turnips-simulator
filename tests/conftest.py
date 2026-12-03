"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.price_generator import Week


@pytest.fixture(scope="session")
def sample_200k() -> dict[str, np.ndarray]:
    """200,000 simulated weeks (spec section 2.5), generated once per session."""
    from turnip.reference_check import simulate

    return simulate(200_000, seed=12_345)


@pytest.fixture
def simple_week() -> Week:
    """A hand-written week used by the environment tests (base 100, pattern 0)."""
    return Week(
        pattern=0,
        base=100,
        prices=np.array([90, 95, 100, 105, 110, 120, 130, 120, 110, 100, 95, 90]),
    )


def run_episode(env, weeks, actions):
    """Reset ``env`` on ``weeks`` and apply ``actions`` one by one.

    Returns ``(rewards, infos, final_obs)``.
    """
    obs, info = env.reset(options={"weeks": weeks})
    rewards, infos = [], []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        infos.append(info)
        if terminated or truncated:
            break
    return rewards, infos, obs
