"""L2 training compatibility. Models are constructed and not trained."""

from __future__ import annotations

import numpy as np
import pytest

from turnip.agents.dqn import DQNPolicy, build_dqn
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.ppo import PPOPolicy, build_ppo
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.agents.ppo_recurrent import (
    RecurrentPPOPolicy,
    assert_predict_integrity,
    build_recurrent_ppo,
)
from turnip.eval_sets import build_split_set
from turnip.metrics import aggregate_episodes, summarize_episodes
from turnip.rollout import run_policy


def _validation_episode():
    eval_set = build_split_set("validation", level="L2", n_weeks=4, n_episodes=1)
    assert eval_set.name == "validation_L2_4w"
    assert eval_set.seed == 200_004
    return eval_set


def _flat_state(state) -> list[np.ndarray]:
    if isinstance(state, tuple):
        arrays: list[np.ndarray] = []
        for part in state:
            arrays.extend(_flat_state(part))
        return arrays
    return [np.asarray(state)]


def _same_state(left, right) -> bool:
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (
            isinstance(left, tuple)
            and isinstance(right, tuple)
            and len(left) == len(right)
            and all(_same_state(a, b) for a, b in zip(left, right, strict=True))
        )
    if left is None or right is None:
        return left is right
    return np.allclose(np.asarray(left), np.asarray(right))


def test_l1_training_environments_keep_their_defaults() -> None:
    ppo_env = make_ppo_env()
    dqn_env = make_dqn_env()
    for env, obs_mode, dimension in ((ppo_env, "min", 17), (dqn_env, "hist", 41)):
        assert env.level == "L1"
        assert env.n_weeks == 1
        assert env.B0 == 100_000
        assert env.weekly_income == 5_000
        assert env.risk_mode == "neutral"
        assert env.auto_liquidate_last_slot is False
        assert env.obs_mode == obs_mode
        assert env.observation_space.shape == (dimension,)
        assert env.action_space.n == 5
        _obs, info = env.reset(seed=0)
        assert env._fixed_weeks is None
        assert int(info["state"]["n_weeks"]) == 1


def test_l2_training_environments_use_the_four_week_configuration() -> None:
    ppo_env = make_ppo_env("L2")
    dqn_env = make_dqn_env("L2")
    assert ppo_env.obs_mode == "min"
    assert dqn_env.obs_mode == "hist"
    for env, dimension in ((ppo_env, 18), (dqn_env, 54)):
        assert env.level == "L2"
        assert env.n_weeks == 4
        assert env.B0 == 100_000
        assert env.weekly_income == 5_000
        assert env.risk_mode == "neutral"
        assert env.auto_liquidate_last_slot is False
        assert env.reward_scale == 100_000
        assert env.observation_space.shape == (dimension,)
        assert env.action_space.n == 5
        _obs, info = env.reset(seed=0)
        assert env._fixed_weeks is None
        assert int(info["state"]["n_weeks"]) == 4
        assert int(info["state"]["bells"]) == 100_000


def test_any_sunday_purchase_is_legal_and_the_episode_lasts_52_steps() -> None:
    env = make_ppo_env("L2")
    for action in range(5):
        _obs, info = env.reset(seed=1)
        bells = int(info["state"]["bells"])
        base = int(info["state"]["base"])
        _obs, _reward, terminated, truncated, info = env.step(action)
        assert not terminated
        assert not truncated
        assert int(info["state"]["week_index"]) == 0
        assert int(info["state"]["held"]) == (bells * action) // (4 * base)

    _obs, info = env.reset(seed=1)
    rewards: list[float] = []
    sunday_cash: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        phase = int(info["state"]["phase"])
        if phase == 0:
            sunday_cash.append(int(info["state"]["bells"]))
        action = 4 if phase in (0, 1) else 0
        _obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        if len(rewards) < 52:
            assert not terminated
        assert not truncated
    assert len(rewards) == 52
    assert terminated
    assert sunday_cash[0] == 100_000
    log = env.week_log
    assert len(log) == 4
    for week in range(1, 4):
        assert sunday_cash[week] == int(log[week - 1]["wealth_end"]) + 5_000
    summary = env.episode_summary()
    trading_profit = int(summary["final_wealth"]) - env.B0 - int(summary["income_total"])
    assert int(summary["income_total"]) == 15_000
    assert int(summary["total_profit"]) == trading_profit
    assert sum(rewards) * env.reward_scale == pytest.approx(trading_profit)


def test_untrained_l2_models_have_compatible_spaces_and_episode_metrics() -> None:
    eval_set = _validation_episode()
    weeks = eval_set.episode(0)
    specs = (
        ("ppo", make_ppo_env("L2"), build_ppo, PPOPolicy, 18),
        ("dqn", make_dqn_env("L2"), build_dqn, DQNPolicy, 54),
        ("ppo_recurrent", make_ppo_env("L2"), build_recurrent_ppo, RecurrentPPOPolicy, 18),
    )
    for name, env, builder, policy_cls, dimension in specs:
        model = builder(env, seed=42)
        assert model.num_timesteps == 0
        assert tuple(model.observation_space.shape) == (dimension,)
        assert int(model.action_space.n) == 5
        obs, info = env.reset(options={"weeks": weeks})
        action, _state = model.predict(np.asarray(obs), deterministic=True)
        assert int(np.asarray(action).reshape(-1)[0]) in range(5)
        frame = run_policy(env, lambda model=model, policy_cls=policy_cls: policy_cls(model), eval_set, policy_name=name)
        episodes = aggregate_episodes(frame, n_weeks=4)
        summary = summarize_episodes(episodes)
        assert len(frame) == 4
        assert int(summary["n_episodes"]) == 1
        assert int(episodes.iloc[0]["n_weeks"]) == 4
        assert int(episodes.iloc[0]["initial_wealth"]) == 100_000
        assert int(episodes.iloc[0]["external_income"]) == 15_000
        assert model.num_timesteps == 0


def test_recurrent_state_crosses_the_three_week_boundaries() -> None:
    env = make_ppo_env("L2")
    model = build_recurrent_ppo(env, seed=42)
    recorded: list[dict] = []
    eval_set = _validation_episode()
    obs, info = env.reset(options={"weeks": eval_set.episode(0)})
    policy = RecurrentPPOPolicy(model, trace=recorded)
    policy.reset(info)
    phases: list[int] = []
    weeks: list[int] = []
    terminated = truncated = False
    while not (terminated or truncated):
        phases.append(int(info["state"]["phase"]))
        weeks.append(int(info["state"]["week_index"]))
        action = policy.act(obs, info)
        obs, _reward, terminated, truncated, info = env.step(action)
    assert len(recorded) == 52
    assert recorded[0]["episode_start"].tolist() == [True]
    assert recorded[0]["in_state"] is None
    for boundary, week_index in ((13, 1), (26, 2), (39, 3)):
        assert phases[boundary] == 0
        assert weeks[boundary] == week_index
        assert recorded[boundary]["episode_start"].tolist() == [False]
        assert recorded[boundary]["in_state"] is not None
        assert _same_state(recorded[boundary]["in_state"], recorded[boundary - 1]["out_state"])
        flat = np.concatenate([np.asarray(part).ravel() for part in _flat_state(recorded[boundary]["in_state"])])
        assert not np.allclose(flat, 0.0)
    assert all(call["episode_start"].tolist() == [False] for call in recorded[1:])

    obs, info = env.reset(options={"weeks": eval_set.episode(0)})
    policy.reset(info)
    policy.act(obs, info)
    assert recorded[-1]["episode_start"].tolist() == [True]
    assert recorded[-1]["in_state"] is None
    assert_predict_integrity(model)
