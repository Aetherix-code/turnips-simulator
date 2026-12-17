"""Tests for the extensions added to close the implementation-spec gaps."""

from __future__ import annotations

from pathlib import Path

import optuna

from turnip.agents.double_dqn import DoubleDQN
from turnip.agents.dqn import build_dqn
from turnip.agents.dqn import make_train_env as make_dqn_env
from turnip.agents.hyperparams import DQNHyperparams
from turnip.agents.ppo import make_train_env as make_ppo_env
from turnip.bayes.provider import BeliefObservationProvider
from turnip.bayes.validation import calibration_study
from turnip.evaluate import (
    build_eval_set,
    evaluate_reference,
    make_env,
    score_frame,
)
from turnip.train import train_run
from turnip.tune import load_search_space, sample_params


def test_new_train_envs_have_expected_geometry() -> None:
    l0 = make_ppo_env("L0")
    assert (l0.level, l0.n_weeks, l0.obs_mode) == ("L0", 1, "pattern_known")
    assert l0.observation_space.shape == (21,)
    l2_12 = make_ppo_env("L2_12")
    assert (l2_12.level, l2_12.n_weeks) == ("L2", 12)
    assert l2_12.observation_space.shape == (18,)
    dqn_env = make_dqn_env("L2_12")
    assert dqn_env.observation_space.shape == (54,)


def test_double_dqn_builder_shapes_and_training_smoke() -> None:
    env = make_dqn_env("L1")
    model = build_dqn(
        env,
        seed=0,
        hyperparams=DQNHyperparams(
            buffer_size=256,
            learning_starts=0,
            batch_size=8,
            train_freq=1,
            gradient_steps=1,
            exploration_fraction=0.1,
        ),
    )
    assert isinstance(model, DoubleDQN)
    before = [parameter.detach().clone() for parameter in model.q_net.parameters()]
    model.learn(total_timesteps=32, progress_bar=False)
    after = [parameter.detach().clone() for parameter in model.q_net.parameters()]
    assert any(not first.equal(second) for first, second in zip(before, after, strict=True))


def test_belief_provider_returns_a_normalized_posterior() -> None:
    provider = BeliefObservationProvider(n_trajectories=2, seed=0)
    env = make_env("L1", "ppo", obs_mode="belief", belief_settings={"n_trajectories": 2})
    # The environment in make_env has its own provider; exercise that one.
    obs, _info = env.reset(options={"weeks": build_eval_set("L1", "validation", n_episodes=1).episode(0)})
    assert obs.shape == (22,)
    ctx = env.obs_context()
    assert ctx.belief is not None
    assert abs(float(ctx.belief.sum()) - 1.0) < 1e-9
    assert ctx.expected_future_max is not None and ctx.expected_future_max >= 0.0
    # Direct provider calls are also deterministic for the same context.
    first = provider(ctx)
    second = provider(ctx)
    assert abs(float(first[0].sum()) - 1.0) < 1e-9
    assert first[1] == second[1]


def test_score_frame_adds_roi_and_primary_metrics() -> None:
    eval_set = build_eval_set("L1", "validation", n_episodes=2)
    frame, _display, _stats = evaluate_reference(
        "threshold", "L1", eval_set, policy_name="threshold"
    )
    _episodes, summary = score_frame(frame, "L1")
    for key in (
        "mean_primary",
        "mean_weekly_trading_profit",
        "roi",
        "cvar5",
        "losing_episode_share",
    ):
        assert key in summary
    assert summary["n_episodes"] == 2


def test_tuning_samples_only_valid_ppo_pairs() -> None:
    study = optuna.create_study()
    search_space = load_search_space(
        Path("configs/optuna/ppo_rec.yaml")
    )
    for _ in range(5):
        trial = study.ask()
        params = sample_params(trial, "ppo_recurrent", "L1", search_space)
        assert params["n_steps"] % params["batch_size"] == 0
        assert params["n_steps"] >= 13
        study.tell(trial, 0.0)


def test_small_calibration_study_shape() -> None:
    summary = calibration_study(n_weeks=2, seed=0, workers=1)
    assert len(summary["expected_calibration_error"]) == 13
    assert summary["n_weeks"] == 2


def test_train_run_smoke_writes_curve() -> None:
    result = train_run(
        algorithm="dqn",
        level_key="L0",
        seed=0,
        steps=64,
        curve_every=32,
        curve_episodes=1,
    )
    assert result["actual_steps"] == 64
    assert len(result["curve"]) >= 1
    assert "final_validation" in result
