"""Regression tests for restoring Recurrent PPO LSTM state after evaluation.

These tests do not call model.learn().
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from turnip.agents.ppo import make_train_env
from turnip.agents.ppo_recurrent import build_recurrent_ppo
from turnip.agents.trial_eval import _clone_tree, evaluate_validation, preserve_training_state


def _states() -> RNNStates:
    hidden = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    return RNNStates(
        pi=(hidden, hidden + 1),
        vf=(hidden + 2, hidden + 3),
    )


def _values(state: RNNStates) -> list[torch.Tensor]:
    return [state.pi[0], state.pi[1], state.vf[0], state.vf[1]]


def test_clone_keeps_rnn_states_and_independent_storage() -> None:
    original = _states()
    cloned = _clone_tree(original)
    assert type(cloned) is RNNStates
    assert cloned.pi[0].shape == original.pi[0].shape
    assert cloned.pi[0].dtype == original.pi[0].dtype
    assert cloned.pi[0].device == original.pi[0].device
    for left, right in zip(_values(original), _values(cloned), strict=True):
        assert torch.equal(left, right)
        assert left.data_ptr() != right.data_ptr()
    cloned.vf[1].add_(10)
    assert torch.equal(original.vf[1], _states().vf[1])


def test_ordinary_tuples_stay_ordinary_tuples() -> None:
    original = (torch.tensor([1.0, 2.0]), (torch.tensor([3.0]),))
    cloned = _clone_tree(original)
    assert type(cloned) is tuple
    assert type(cloned[1]) is tuple
    assert torch.equal(cloned[0], original[0])
    assert cloned[0].data_ptr() != original[0].data_ptr()


def test_preserve_restores_actor_and_critic_state_after_success() -> None:
    original = _states()
    model = SimpleNamespace(_last_lstm_states=original, _last_episode_starts=np.ones(1, dtype=bool))

    def disturb() -> str:
        model._last_lstm_states = RNNStates(
            pi=(torch.zeros(1, 1, 8), torch.zeros(1, 1, 8)),
            vf=(torch.zeros(1, 1, 8), torch.zeros(1, 1, 8)),
        )
        model._last_episode_starts = np.zeros(1, dtype=bool)
        return "ok"

    assert preserve_training_state(model, disturb) == "ok"
    restored = model._last_lstm_states
    assert type(restored) is RNNStates
    for left, right in zip(_values(original), _values(restored), strict=True):
        assert torch.equal(left, right)
        assert left.data_ptr() != right.data_ptr()
        assert right.shape == left.shape
        assert right.dtype == left.dtype
        assert right.device == left.device
    restored.pi[0].add_(5)
    assert torch.equal(original.pi[0], _states().pi[0])
    assert bool(model._last_episode_starts[0]) is True


def test_preserve_restores_rnn_states_after_an_exception() -> None:
    original = _states()
    model = SimpleNamespace(_last_lstm_states=original)

    def disturb() -> None:
        model._last_lstm_states.pi[0].add_(100)
        model._last_lstm_states = RNNStates(
            pi=(torch.zeros(1, 1, 8), torch.zeros(1, 1, 8)),
            vf=(torch.zeros(1, 1, 8), torch.zeros(1, 1, 8)),
        )
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        preserve_training_state(model, disturb)
    restored = model._last_lstm_states
    assert type(restored) is RNNStates
    assert restored.pi[0].shape == (1, 1, 8)
    assert restored.pi[0].dtype == torch.float32
    assert restored.pi[0].device.type == "cpu"
    assert torch.equal(restored.pi[0], torch.arange(8, dtype=torch.float32).reshape(1, 1, 8))
    assert torch.equal(restored.vf[1], _states().vf[1])
    assert restored.pi[0].data_ptr() != original.pi[0].data_ptr()


def test_untrained_evaluation_leaves_pi_and_vf_accessible() -> None:
    """One validation episode checks restoration. Its return is not a result."""
    train_env = make_train_env("L1")
    model = build_recurrent_ppo(train_env, seed=42)
    current = model._last_lstm_states
    assert type(current) is RNNStates
    hidden = torch.arange(current.pi[0].numel(), dtype=current.pi[0].dtype, device=current.pi[0].device)
    hidden = hidden.reshape(current.pi[0].shape)
    original = RNNStates(pi=(hidden, hidden + 1), vf=(hidden + 2, hidden + 3))
    model._last_lstm_states = original
    training = bool(model.policy.training)

    evaluate_validation(
        model,
        make_train_env("L1"),
        algorithm="ppo_recurrent",
        level="L1",
        n_episodes=1,
        offset=0,
    )

    restored = model._last_lstm_states
    assert type(restored) is RNNStates
    assert torch.equal(restored.pi[0], original.pi[0])
    assert torch.equal(restored.pi[1], original.pi[1])
    assert torch.equal(restored.vf[0], original.vf[0])
    assert torch.equal(restored.vf[1], original.vf[1])
    assert restored.pi[0].data_ptr() != original.pi[0].data_ptr()
    assert restored.vf[0].data_ptr() != original.vf[0].data_ptr()
    assert model.policy.training is training
