"""Trial runner tests. No test calls model.learn()."""

from __future__ import annotations

import inspect
import json
import random

import numpy as np
import pytest
import torch

from turnip.agents.ppo import make_train_env
from turnip.agents.ppo_recurrent import assert_predict_integrity, load_recurrent_ppo
from turnip.agents.trial_config import (
    TrialConfig,
    read_json,
    validation_slice,
)
from turnip.agents.trial_eval import evaluate_validation, preserve_training_state
from turnip.agents.trial_runner import (
    DQN_AFTER_UPDATE,
    DQN_NO_UPDATE,
    ON_POLICY_TIMING,
    MilestoneCallback,
    TrialRunner,
    execute_learn,
)
from turnip.eval_sets import build_split_set


def _config(tmp_path, **overrides) -> TrialConfig:
    payload = {
        "algorithm": "ppo",
        "level": "L1",
        "seed": 42,
        "hyperparams": {},
        "total_timesteps": 256,
        "milestones": [128, 256],
        "n_validation_episodes": 1,
        "validation_offset": 0,
        "trial_id": "ppo-l1-seed42",
        "output_dir": tmp_path / "ppo-l1-seed42",
    }
    payload.update(overrides)
    return TrialConfig(**payload)


def _fake_metrics(**extra):
    payload = {
        "objective_name": "mean_weekly_trading_profit",
        "objective": 1.0,
        "mean": 1.0,
        "median": 1.0,
        "sd": None,
        "losing_share": 0.0,
        "cvar5": 1.0,
        "purchase_frequency": 1.0,
        "purchase_fraction": 1.0,
        "mean_spoiled": 0.0,
    }
    payload.update(extra)
    return payload


class _Policy:
    training = True

    def set_training_mode(self, mode: bool) -> None:
        self.training = mode


class _Buffer:
    def __init__(self) -> None:
        self.pos = 3
        self.full = False


class _FakeModel:
    def __init__(self, *, algorithm: str = "ppo") -> None:
        self.algorithm = algorithm
        self.num_timesteps = 0
        self.policy = _Policy()
        self.replay_buffer = _Buffer()
        self.rollout_buffer = _Buffer()
        self._last_lstm_states = (torch.ones(2, 1, 4), torch.ones(2, 1, 4))
        self.train_calls = 0
        self.collect_calls = 0
        self.saved = None

    def train(self) -> None:
        self.train_calls += 1

    def collect_rollouts(self, *args, **kwargs):
        del args, kwargs
        self.collect_calls += 1
        return True

    def save(self, path) -> None:
        path = path if str(path).endswith(".zip") else path.with_suffix(".zip")
        path.write_text("saved", encoding="utf-8")
        self.saved = path


def test_trial_config_round_trip_uses_historical_defaults(tmp_path) -> None:
    config = _config(tmp_path, hyperparams={"learning_rate": 1e-4})
    restored = TrialConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored.algorithm == "ppo"
    assert restored.level == "L1"
    assert restored.seed == 42
    assert restored.total_timesteps == 256
    assert restored.declared_horizon == 256
    assert restored.milestones == (128, 256)
    assert restored.hyperparams["learning_rate"] == 1e-4
    assert restored.hyperparams["gamma"] == 1.0
    assert restored.hyperparams["n_steps"] == 128
    assert restored.hyperparams["ent_coef"] == 0.0
    assert restored.hyperparams["net_arch"] == [64, 64]
    assert restored.training_mode == "direct"
    assert restored.n_envs == 1
    assert restored.device == "cpu"
    assert restored.split == "validation"
    assert restored.to_dict()["learn_calls"] == 1
    assert restored.to_dict()["reset_num_timesteps"] is True


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"split": "test"}, "test"),
        ({"gamma": 0.99}, "gamma"),
        ({"hyperparams": {"gamma": 0.99}}, "gamma"),
        ({"training_mode": "curriculum"}, "direct"),
        ({"n_envs": 8}, "environment"),
        ({"device": "cuda"}, "cpu"),
        ({"milestones": [200, 100]}, "strictly increasing"),
        ({"milestones": [400]}, "horizon"),
        ({"algorithm": "a2c"}, "algorithm"),
        ({"level": "L3"}, "level"),
    ],
)
def test_trial_config_rejects_invalid_trials(tmp_path, overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        _config(tmp_path, **overrides)


def test_validation_slice_repeats_the_same_validation_prefix() -> None:
    first = validation_slice("L1", 2, 1)
    second = validation_slice("L1", 2, 1)
    full = build_split_set("validation", level="L1", n_weeks=1, n_episodes=4)
    assert first.seed == 200001
    assert np.array_equal(first.prices, second.prices)
    assert np.array_equal(first.prices, full.prices[1:3])
    l2 = validation_slice("L2", 1, 0)
    assert l2.seed == 200004
    assert l2.n_weeks == 4
    with pytest.raises(ValueError, match="test"):
        from turnip.agents.trial_config import require_validation_split

        require_validation_split("test")


def test_execute_learn_declares_one_full_horizon() -> None:
    source = inspect.getsource(execute_learn)
    assert source.count(".learn(") == 1
    assert "reset_num_timesteps=True" in source
    assert "total_timesteps=total_timesteps" in source


def test_on_policy_scores_only_after_the_gradient_update(tmp_path) -> None:
    config = _config(tmp_path, milestones=[100, 200], total_timesteps=256)
    seen: list[str] = []
    model = _FakeModel()

    def evaluate(model, env, **kwargs):
        del model, env, kwargs
        seen.append("eval")
        return _fake_metrics()

    callback = MilestoneCallback(config, object(), evaluate=evaluate)
    callback.install(model)
    model.num_timesteps = 100
    assert callback.on_step() is True
    callback.on_rollout_end()
    assert seen == []
    model.num_timesteps = 128
    model.train()
    assert seen == ["eval"]
    assert model.train_calls == 1
    record = read_json(tmp_path / "ppo-l1-seed42" / "checkpoints" / "step_000128_milestone_100.json")
    assert record["checkpoint_timing"] == ON_POLICY_TIMING
    assert record["gradient_update_applied"] is True
    assert record["milestone"] == 100
    assert record["declared_horizon"] == 256
    callback.uninstall(model)
    assert "train" not in model.__dict__
    before = model.train_calls
    model.train()
    assert model.train_calls == before + 1
    assert seen == ["eval"]


def test_dqn_reports_whether_the_gradient_update_ran(tmp_path) -> None:
    config = _config(
        tmp_path,
        algorithm="dqn",
        trial_id="dqn-timing",
        output_dir=tmp_path / "dqn-timing",
        milestones=[4, 8],
        total_timesteps=16,
    )
    model = _FakeModel(algorithm="dqn")
    callback = MilestoneCallback(
        config,
        object(),
        evaluate=lambda *args, **kwargs: _fake_metrics(),
    )
    callback.model = model
    model.num_timesteps = 4
    callback.on_step()
    callback.on_rollout_end()
    assert callback.checkpoints == []
    callback.on_training_end()
    warmup = read_json(tmp_path / "dqn-timing" / "checkpoints" / "step_000004_milestone_4.json")
    assert warmup["checkpoint_timing"] == DQN_NO_UPDATE
    assert warmup["gradient_update_applied"] is False
    assert "learning_starts" in warmup["dqn_checkpoint_note"]

    model.num_timesteps = 8
    callback.on_rollout_end()
    callback.after_gradient_update()
    updated = read_json(tmp_path / "dqn-timing" / "checkpoints" / "step_000008_milestone_8.json")
    assert updated["checkpoint_timing"] == DQN_AFTER_UPDATE
    assert updated["gradient_update_applied"] is True
    assert "after model.train" in updated["dqn_checkpoint_note"]


def test_pruning_stops_before_the_next_rollout(tmp_path) -> None:
    config = _config(tmp_path, milestones=[128], total_timesteps=256)
    model = _FakeModel()
    callback = MilestoneCallback(
        config,
        object(),
        prune=lambda metrics: metrics["objective"] == 1.0,
        evaluate=lambda *args, **kwargs: _fake_metrics(),
    )
    callback.install(model)
    model.num_timesteps = 128
    callback.after_gradient_update()
    assert callback.stop_requested is True
    assert callback.pruned_at == 128
    assert model.collect_rollouts() is False
    assert model.collect_calls == 0
    callback.uninstall(model)


def test_runner_records_the_horizon_before_a_single_learn_call(tmp_path) -> None:
    config = _config(tmp_path)
    calls: list[int] = []

    def learn(model, total, callback) -> None:
        calls.append(total)
        status = read_json(config.output_dir / "trial_status.json")
        effective = read_json(config.output_dir / "effective_config.json")
        assert status["status"] == "running"
        assert (config.output_dir / "checkpoints").is_dir()
        assert effective["declared_horizon"] == 256
        assert effective["learn_calls"] == 1
        assert effective["reset_num_timesteps"] is True
        assert effective["gamma_built"] == 1.0
        assert effective["n_envs_built"] == 1
        assert effective["device"] == "cpu"
        assert effective["observation_shape"] == [17]
        assert effective["hyperparams"]["ent_coef"] == 0.0
        assert effective["hyperparams"]["n_epochs"] == 10
        assert "predict" not in model.__dict__
        py_state = random.getstate()
        np_state = np.random.get_state()
        pos = model.rollout_buffer.pos
        model.num_timesteps = 128
        callback.after_gradient_update()
        assert random.getstate() == py_state
        assert np.array_equal(np.random.get_state()[1], np_state[1])
        assert model.rollout_buffer.pos == pos
        assert "train" in model.__dict__

    summary = TrialRunner(config).run(learn=learn)
    assert calls == [256]
    assert summary["status"] == "completed"
    assert summary["actual_timesteps"] == 128
    assert summary["learn_calls"] == 1
    checkpoint = read_json(
        config.output_dir / "checkpoints" / "step_000128_milestone_128.json"
    )
    metrics = checkpoint["metrics"]
    assert metrics["objective_name"] == "mean_weekly_trading_profit"
    assert metrics["split"] == "validation"
    assert metrics["episode_ids"] == [0]
    assert metrics["n_episodes"] == 1
    assert metrics["diagnostics"]["n_sunday_decisions"] == 1
    assert len(metrics["diagnostics"]["mean_sunday_probabilities"]) == 5
    assert read_json(config.output_dir / "trial_status.json")["status"] == "completed"
    with pytest.raises(FileExistsError, match="not restarted"):
        TrialRunner(config).run(learn=learn)


def test_dqn_runner_uses_history_and_labels_the_update(tmp_path) -> None:
    config = _config(
        tmp_path,
        algorithm="dqn",
        trial_id="dqn-l1",
        output_dir=tmp_path / "dqn-l1",
        milestones=[4],
        total_timesteps=32,
    )

    def learn(model, total, callback) -> None:
        assert total == 32
        assert list(model.observation_space.shape) == [41]
        assert model.gamma == 1.0
        assert model.learning_starts == 1000
        model.num_timesteps = 4
        callback.on_rollout_end()
        callback.after_gradient_update()

    summary = TrialRunner(config).run(learn=learn)
    record = read_json(config.output_dir / "checkpoints" / "step_000004_milestone_4.json")
    assert record["checkpoint_timing"] == DQN_AFTER_UPDATE
    assert record["metrics"]["diagnostics"]["mean_sunday_q"]
    assert len(record["metrics"]["diagnostics"]["mean_sunday_q"]) == 5
    assert summary["status"] == "completed"


def test_pruned_trial_saves_the_model_and_is_not_restarted(tmp_path) -> None:
    config = _config(tmp_path, trial_id="prune-me", output_dir=tmp_path / "prune-me", milestones=[128])

    def learn(model, total, callback) -> None:
        del total
        model.num_timesteps = 128
        callback.after_gradient_update()

    summary = TrialRunner(config).run(learn=learn, prune=lambda metrics: True)
    assert summary["status"] == "pruned"
    assert summary["pruned_at_milestone"] == 128
    assert (config.output_dir / "model.zip").exists()
    assert read_json(config.output_dir / "trial_status.json")["status"] == "pruned"
    with pytest.raises(FileExistsError, match="pruned"):
        TrialRunner(config).run(learn=learn)


def test_failed_trial_keeps_the_error_and_is_not_restarted(tmp_path) -> None:
    config = _config(tmp_path, trial_id="boom", output_dir=tmp_path / "boom", milestones=[128])

    def learn(model, total, callback) -> None:
        del model, total, callback
        raise RuntimeError("stopped before any gradient update")

    with pytest.raises(RuntimeError, match="stopped before any gradient update"):
        TrialRunner(config).run(learn=learn)
    status = read_json(config.output_dir / "trial_status.json")
    assert status["status"] == "failed"
    assert "RuntimeError" in status["error"]
    with pytest.raises(FileExistsError, match="failed"):
        TrialRunner(config).run(learn=learn)


def test_recurrent_l2_eval_resets_between_episodes_and_saves_cleanly(tmp_path) -> None:
    config = _config(
        tmp_path,
        algorithm="ppo_recurrent",
        level="L2",
        trial_id="rppo-l2",
        output_dir=tmp_path / "rppo-l2",
        milestones=[32],
        total_timesteps=128,
        n_validation_episodes=1,
        validation_offset=0,
    )

    def learn(model, total, callback) -> None:
        assert total == 128
        assert list(model.observation_space.shape) == [18]
        assert model.policy.shared_lstm is False
        assert model.policy.enable_critic_lstm is True
        assert "predict" not in model.__dict__
        model.num_timesteps = 32
        callback.after_gradient_update()

    summary = TrialRunner(config).run(learn=learn)
    record = read_json(config.output_dir / "checkpoints" / "step_000032_milestone_32.json")
    metrics = record["metrics"]
    assert metrics["objective_name"] == "mean_terminal_wealth"
    assert metrics["scenario_seed"] == 200004
    assert metrics["diagnostics"]["n_sunday_decisions"] == 4
    assert metrics["diagnostics"]["episode_start_decisions"] == 1
    assert metrics["diagnostics"]["continued_decisions"] == 51
    assert record["checkpoint_timing"] == ON_POLICY_TIMING
    loaded = load_recurrent_ppo(config.output_dir / "model.zip")
    assert_predict_integrity(loaded)
    assert loaded.policy.lstm_actor.hidden_size == 64
    assert "predict" not in loaded.__dict__
    assert summary["model_path"].endswith("model.zip")


def test_evaluation_restores_training_state() -> None:
    model = _FakeModel()
    model._last_episode_starts = np.ones(1, dtype=bool)

    def disturb() -> str:
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        model.policy.training = False
        model.replay_buffer.pos = 99
        model.replay_buffer.full = True
        model.rollout_buffer.pos = 99
        model._last_lstm_states = (torch.zeros(2, 1, 4), torch.zeros(2, 1, 4))
        model._last_episode_starts = np.zeros(1, dtype=bool)
        return "ok"

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    lstm = tuple(tensor.clone() for tensor in model._last_lstm_states)
    assert preserve_training_state(model, disturb) == "ok"
    assert random.getstate() == py_state
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert model.policy.training is True
    assert model.replay_buffer.pos == 3
    assert model.replay_buffer.full is False
    assert model.rollout_buffer.pos == 3
    assert torch.equal(model._last_lstm_states[0], lstm[0])
    assert bool(model._last_episode_starts[0]) is True


def test_offset_slice_is_scored_on_a_separate_validation_environment(tmp_path) -> None:
    """Wiring check only. The untrained return is not a performance result."""
    config = _config(tmp_path, trial_id="contract", output_dir=tmp_path / "contract", milestones=[8])
    holder: dict = {}

    def learn(model, total, callback) -> None:
        del total
        holder["model"] = model
        model.num_timesteps = 8
        callback.after_gradient_update()

    TrialRunner(config).run(learn=learn)
    metrics = evaluate_validation(
        holder["model"],
        make_train_env("L1"),
        algorithm="ppo",
        level="L1",
        n_episodes=1,
        offset=2,
    )
    assert metrics["episode_ids"] == [2]
    assert metrics["validation_offset"] == 2
    assert metrics["split"] == "validation"
    assert metrics["objective_name"] == "mean_weekly_trading_profit"
    assert metrics["scenario_seed"] == 200001
