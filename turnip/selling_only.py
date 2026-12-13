"""Diagnostic wrapper that removes the Sunday purchase from the agent's control.

This is not a replacement for :class:`turnip.env.TurnipEnv`. The inner
environment still buys, holds, sells, and spoils exactly as before. On each
Sunday the wrapper purchases the full affordable quantity, then hands the
agent the Monday observation and that week's twelve selling decisions. The
Sunday cash-flow reward is added to the next selling step, including the
Monday that follows an internal week boundary. The sum of the agent's rewards
therefore still equals trading profit divided by the reward scale.

An L1 episode is twelve agent decisions. An L2 episode is twelve per week.
Saturday of a non-final week does not terminate the wrapper: the inner
environment opens the next Sunday, the wrapper buys, and the agent continues.
The episode terminates only when the inner environment does, after the last
week. Recurrent state is not reset here; a false ``terminated`` flag is what
lets it cross those boundaries.

The observation is the inner environment's public observation. ``privileged``
and the hidden week fields are removed from ``info``.
"""

from __future__ import annotations

from collections.abc import Mapping

import gymnasium as gym
import numpy as np

from turnip.env import TurnipEnv

BUY_ALL = TurnipEnv.ACTION_FRACTIONS.index(1.0)
"""Sunday action that spends the whole budget. It is 4."""

_HIDDEN_WEEK_KEYS = frozenset(
    {"pattern", "pattern_name", "prices", "max_price", "best_slot"}
)


def _hide_week_fields(record: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in record.items() if key not in _HIDDEN_WEEK_KEYS}


def agent_info(info: Mapping[str, object]) -> dict[str, object]:
    """Copy ``info`` without the hidden pattern or the week's future prices."""
    cleaned = dict(info)
    cleaned.pop("privileged", None)
    finished = cleaned.get("finished_week")
    if isinstance(finished, Mapping):
        cleaned["finished_week"] = _hide_week_fields(finished)
    episode = cleaned.get("episode")
    if isinstance(episode, Mapping) and "patterns" in episode:
        public_episode = dict(episode)
        public_episode.pop("patterns", None)
        weekly = public_episode.get("weekly")
        if isinstance(weekly, list):
            public_episode["weekly"] = [
                _hide_week_fields(row) if isinstance(row, Mapping) else row for row in weekly
            ]
        cleaned["episode"] = public_episode
    return cleaned


class SellingOnlyEnv(gym.Wrapper):
    """Sunday is bought in full, and the agent only sells.

    Action ``0..4`` still sells ``0, 1/4, ..., 4/4`` of the current inventory.
    Price generation, integer trading, cash carry, income, and spoilage stay
    inside :class:`TurnipEnv`. L1 is one week and twelve agent steps. A longer
    episode, including four-week L2, is twelve agent steps per week.
    """

    def __init__(self, env: TurnipEnv) -> None:
        super().__init__(env)
        self._pending_buy_reward: float | None = None
        self._done = False

    @property
    def week_log(self) -> list[dict]:
        """Per-week records from the inner environment."""
        return self.env.unwrapped.week_log

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Buy 100% on the first Sunday and return the Monday observation."""
        self.env.reset(seed=seed, options=options)
        obs, info = self._purchase_sunday()
        self._done = False
        return obs, agent_info(info)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """Apply one selling action. The next reward includes a pending purchase."""
        if self._done:
            raise RuntimeError("step() called after the selling episode ended")
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        if self._pending_buy_reward is not None:
            reward += self._pending_buy_reward
            self._pending_buy_reward = None
        # Saturday of a non-final week opens the next Sunday inside this step.
        # Buy it now, but carry that cost onto the next Monday the agent sees.
        if not terminated and not truncated and int(info["state"]["phase"]) == 0:
            obs, info = self._purchase_sunday()
        self._done = bool(terminated or truncated)
        return obs, reward, bool(terminated), bool(truncated), agent_info(info)

    def _purchase_sunday(self) -> tuple[np.ndarray, dict[str, object]]:
        """Buy the maximum affordable quantity and remember its reward."""
        obs, buy_reward, terminated, truncated, info = self.env.step(BUY_ALL)
        if terminated or truncated:
            raise RuntimeError("the automatic Sunday purchase ended the episode")
        if int(info["state"]["phase"]) != 1:
            raise RuntimeError("the automatic Sunday purchase did not reach Monday")
        self._pending_buy_reward = float(buy_reward)
        return obs, info
