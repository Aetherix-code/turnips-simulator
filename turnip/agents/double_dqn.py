"""Double DQN on top of Stable-Baselines3's DQN.

Stable-Baselines3 2.9 DQN uses ``max_a Q_target(s', a)`` for its TD target.
Double DQN uses the online network to choose ``a*`` and the target network to
evaluate it:

    y = r + gamma * Q_target(s', argmax_a Q_online(s', a))

Only the target computation changes. The replay buffer, target network,
epsilon-greedy exploration, Huber loss, Adam, and target update interval are
the library implementations.
"""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import DQN
from torch.nn import functional as F


def double_dqn_target(
    q_online: th.nn.Module,
    q_target: th.nn.Module,
    next_observations: th.Tensor,
    rewards: th.Tensor,
    dones: th.Tensor,
    discounts: th.Tensor | float,
) -> th.Tensor:
    """``r + gamma * Q_target(s', argmax_a Q_online(s', a))``, zero after terminal."""
    with th.no_grad():
        next_actions = q_online(next_observations).argmax(dim=1, keepdim=True)
        next_values = q_target(next_observations).gather(1, next_actions)
        return rewards + (1 - dones) * discounts * next_values


class DoubleDQN(DQN):
    """SB3 ``DQN`` whose bootstrap target is computed with Double DQN."""

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses: list[float] = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env
            )
            discounts = (
                replay_data.discounts if replay_data.discounts is not None else self.gamma
            )

            target_q_values = double_dqn_target(
                self.q_net,
                self.q_net_target,
                replay_data.next_observations,
                replay_data.rewards,
                replay_data.dones,
                discounts,
            )

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(
                current_q_values, dim=1, index=replay_data.actions.long()
            )
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(float(loss.item()))

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))


__all__ = ["DoubleDQN", "double_dqn_target"]
