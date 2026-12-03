"""The turnip-market Gymnasium environment (levels L0, L1, L2).

Episode structure
-----------------
A week has 13 decision points: Sunday (buy turnips from Daisy Mae) and the 12
selling slots (Monday AM .. Saturday PM). Unsold turnips spoil at the end of the
week. On ``L2`` an episode chains ``n_weeks`` weeks, wealth carries over, and a
fixed weekly income is paid at the start of weeks 2..N so that a bad week is not
an absorbing state.

Actions
-------
``Discrete(5)``: the action index ``a`` is the numerator of the fraction
``a / 4`` in ``{0, 1/4, 1/2, 3/4, 1}``. Its meaning depends on the phase:

* Sunday: buy ``floor(a / 4 * bells / base)`` turnips for ``base`` bells each.
* Selling slot: sell ``floor(a / 4 * held)`` turnips at the slot price
  (``a = 4`` sells everything).
* On Sunday ``a = 0`` means "do not buy"; on a selling slot ``a = 0`` means
  "wait".

Every action is always legal, so no action masking is needed.

Reward
------
``neutral`` mode: ``r_t = Δbells / reward_scale`` with ``reward_scale = B0`` and
``γ = 1``, so the episode return is the episode profit in units of the initial
budget. Buying gives a negative reward, each sale a positive one.

``log`` mode (risk-sensitive, L2): the reward is ``0`` on every step except the
last slot of each week, where ``r = log(W_end / W_start_of_week)``. Uncertainty
in the weekly profit is then punished like a log-utility investor would punish
it, which is what makes the purchase-size action non-trivial.

Determinism
-----------
All randomness comes from ``self.np_random`` (a ``numpy.random.Generator``).
``reset(seed=s)`` fixes the whole episode, and ``reset(options={"weeks": [...]})``
replays a fixed price series, which is how every agent is evaluated on exactly
the same weeks (see :mod:`turnip.eval_sets`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from turnip import obs as obs_module
from turnip.obs import ObsContext
from turnip.price_generator import (
    N_SLOTS,
    PATTERN_NAMES,
    Week,
    gen_week,
    sample_initial_pattern,
)

BeliefProvider = Callable[[ObsContext], "tuple[np.ndarray, float]"]
"""Callable returning ``(posterior over the 4 patterns, E[future max ratio])``.

Phase 2 plugs the Bayesian filter in here; the environment never sees the true
pattern while calling it (the provider receives an :class:`ObsContext`, which
has no privileged fields).
"""


class TurnipEnv(gym.Env):
    """Animal Crossing: New Horizons turnip market as a Gymnasium environment."""

    metadata = {"render_modes": []}

    ACTION_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    """Fraction of the money (Sunday) / inventory (selling) used by each action."""

    RISK_MODES: tuple[str, ...] = ("neutral", "log")

    def __init__(
        self,
        *,
        level: str = "L1",
        n_weeks: int = 1,
        B0: int = 100_000,
        weekly_income: int | None = None,
        obs_mode: str | None = None,
        risk_mode: str = "neutral",
        auto_liquidate_last_slot: bool = False,
        reward_scale: float | None = None,
        seed: int | None = None,
        belief_provider: BeliefProvider | None = None,
    ) -> None:
        super().__init__()

        if level not in obs_module.LEVELS:
            raise ValueError(f"level must be one of {obs_module.LEVELS}, got {level!r}")
        self.level = level

        n_weeks = int(n_weeks)
        if level == "L2":
            if n_weeks < 1:
                raise ValueError(f"n_weeks must be >= 1 on L2, got {n_weeks}")
        elif n_weeks != 1:
            raise ValueError(
                f"level {level!r} is a single-week episode; use level='L2' for n_weeks > 1"
            )
        self.n_weeks = n_weeks

        if obs_mode is None:
            obs_mode = "pattern_known" if level == "L0" else "min"
        obs_module.validate(obs_mode, level)
        self.obs_mode = obs_mode

        if risk_mode not in self.RISK_MODES:
            raise ValueError(f"risk_mode must be one of {self.RISK_MODES}, got {risk_mode!r}")
        self.risk_mode = risk_mode

        self.B0 = int(B0)
        if self.B0 <= 0:
            raise ValueError(f"B0 must be positive, got {B0}")
        self.weekly_income = int(self.B0 // 20 if weekly_income is None else weekly_income)
        if self.weekly_income < 0:
            raise ValueError(f"weekly_income must be >= 0, got {weekly_income}")
        self.reward_scale = float(self.B0 if reward_scale is None else reward_scale)
        if self.reward_scale <= 0:
            raise ValueError(f"reward_scale must be positive, got {reward_scale}")
        self.auto_liquidate_last_slot = bool(auto_liquidate_last_slot)

        if obs_mode == "belief" and belief_provider is None:
            raise ValueError(
                "obs_mode='belief' requires a belief_provider (Phase 2: turnip.bayes.filter)"
            )
        self._belief_provider = belief_provider

        self.action_space = spaces.Discrete(len(self.ACTION_FRACTIONS))
        low, high = obs_module.obs_bounds(obs_mode, level)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        if seed is not None:
            super().reset(seed=int(seed))

        # Episode state (all re-initialised by reset()).
        self._phase: int = 0
        self._week_index: int = 0
        self._held: int = 0
        self._bells: int = self.B0
        self._week_start_bells: int = self.B0
        self._bought: int = 0
        self._spent: int = 0
        self._revenue: int = 0
        self._forced_sold: int = 0
        self._sold: int = 0
        self._weeks: list[Week] = []
        self._fixed_weeks: list[Week] | None = None
        self._next_prev_pattern: int = 0
        self._history_ratios: np.ndarray = np.zeros(N_SLOTS)
        self._history_mask: np.ndarray = np.zeros(N_SLOTS)
        self._prev_week_ratios: np.ndarray = np.zeros(N_SLOTS)
        self._started = False
        self._week_log: list[dict] = []

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Start a new episode.

        ``options`` (all optional):

        ``weeks``
            Sequence of :class:`turnip.price_generator.Week`, one per week of the
            episode. Used to replay a fixed evaluation set (common random
            numbers). Their length must equal ``n_weeks``.
        ``prev_pattern``
            Pattern that precedes the first week when ``weeks`` is not given
            (default: drawn from the stationary distribution).
        """
        super().reset(seed=seed)
        options = dict(options or {})

        fixed = options.get("weeks")
        if fixed is not None:
            weeks = list(fixed)  # type: ignore[arg-type]
            if len(weeks) != self.n_weeks:
                raise ValueError(
                    f"options['weeks'] has {len(weeks)} weeks but n_weeks={self.n_weeks}"
                )
            self._fixed_weeks = weeks
        else:
            self._fixed_weeks = None
            prev = options.get("prev_pattern")
            self._next_prev_pattern = (
                sample_initial_pattern(self.np_random) if prev is None else int(prev)
            )

        self._weeks = []
        self._week_index = 0
        self._held = 0
        self._bells = self.B0
        self._week_log = []
        self._history_ratios = np.zeros(N_SLOTS)
        self._history_mask = np.zeros(N_SLOTS)
        self._prev_week_ratios = np.zeros(N_SLOTS)
        self._started = True
        self._begin_week()

        return self._observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one action and advance the clock by one decision point."""
        if not self._started:
            raise RuntimeError("step() called before reset()")

        action = int(action)
        if not 0 <= action < len(self.ACTION_FRACTIONS):
            raise ValueError(f"action must be in 0..{len(self.ACTION_FRACTIONS) - 1}, got {action}")

        week = self._weeks[-1]
        phase_before = self._phase
        price: int
        delta_bells: int

        if phase_before == 0:
            # Sunday: buy turnips. Integer arithmetic gives floor(a/4 * bells / base).
            price = int(week.base)
            n_buy = (self._bells * action) // (4 * week.base)
            cost = n_buy * week.base
            self._bells -= cost
            self._held += n_buy
            self._bought += n_buy
            self._spent += cost
            delta_bells = -cost
        else:
            # Monday AM .. Saturday PM: sell a fraction of the inventory.
            slot = phase_before - 1
            price = int(week.prices[slot])
            n_sell = (self._held * action) // 4
            revenue = n_sell * price
            self._bells += revenue
            self._held -= n_sell
            self._revenue += revenue
            self._sold += n_sell
            self._history_ratios[slot] = price / week.base
            self._history_mask[slot] = 1.0
            delta_bells = revenue

        self._phase = phase_before + 1

        reward = 0.0 if self.risk_mode == "log" else self._scale(delta_bells)
        terminated = False
        finished_week: dict | None = None

        if self._phase > N_SLOTS:
            # End of the week: optional forced liquidation, spoilage, bookkeeping.
            finished_week = self._end_week()
            if self.risk_mode == "log":
                reward = self._log_weekly_reward(finished_week)
            if self._week_index + 1 >= self.n_weeks:
                terminated = True
            else:
                self._week_index += 1
                self._begin_week()

        info = self._info(
            last_action=action,
            last_price=price,
            last_delta_bells=delta_bells,
            finished_week=finished_week,
        )
        if terminated:
            info["episode"] = self.episode_summary()

        return self._observation(), float(reward), terminated, False, info

    def render(self) -> None:  # pragma: no cover - nothing to render
        """No rendering: the environment is text-only."""
        return None

    # ------------------------------------------------------------------ #
    # Week lifecycle
    # ------------------------------------------------------------------ #
    def _begin_week(self) -> None:
        """Load the week's prices and reset the per-week counters."""
        self._phase = 0
        self._bought = 0
        self._spent = 0
        self._revenue = 0
        self._forced_sold = 0
        self._sold = 0
        self._history_ratios = np.zeros(N_SLOTS)
        self._history_mask = np.zeros(N_SLOTS)
        self._load_week(self._week_index)
        if self._week_index > 0:
            # Weekly income from weeks 2..N keeps a catastrophic week recoverable.
            self._bells += self.weekly_income
        self._week_start_bells = self._bells

    def _load_week(self, index: int) -> None:
        if self._fixed_weeks is not None:
            week = self._fixed_weeks[index]
        else:
            week = gen_week(self.np_random, self._next_prev_pattern)
        self._next_prev_pattern = week.pattern
        self._weeks.append(week)

    def _end_week(self) -> dict:
        """Close the current week: liquidate (optional), spoil, and log the result."""
        week = self._weeks[-1]

        if self.auto_liquidate_last_slot and self._held > 0:
            revenue = self._held * int(week.prices[-1])
            self._bells += revenue
            self._revenue += revenue
            self._forced_sold += self._held
            self._held = 0

        spoiled = self._held
        profit = self._revenue - self._spent
        record = {
            "week_index": int(self._week_index),
            "pattern": int(week.pattern),
            "pattern_name": PATTERN_NAMES[week.pattern],
            "base": int(week.base),
            "prices": week.prices.copy(),
            "max_price": week.max_price,
            "best_slot": week.best_slot,
            "bought": int(self._bought),
            "sold": int(self._sold + self._forced_sold),
            "spent": int(self._spent),
            "revenue": int(self._revenue),
            "forced_sold": int(self._forced_sold),
            "spoiled": int(spoiled),
            "profit": int(profit),
            "profit_ratio": float(profit / (self._bought * week.base)) if self._bought else 0.0,
            "wealth_start": int(self._week_start_bells),
            "wealth_end": int(self._bells),
        }
        self._held = 0
        self._prev_week_ratios = self._history_ratios.copy()
        self._week_log.append(record)
        return record

    def _log_weekly_reward(self, record: dict) -> float:
        """Risk-sensitive reward: the week's log-return on wealth."""
        start = float(max(record["wealth_start"], 1))
        end = float(max(record["wealth_end"], 1))
        return float(math.log(end) - math.log(start))

    def _scale(self, delta_bells: float) -> float:
        return float(delta_bells) / self.reward_scale

    # ------------------------------------------------------------------ #
    # Observation / info
    # ------------------------------------------------------------------ #
    def _current_price(self) -> int:
        week = self._weeks[-1]
        if self._phase == 0:
            return int(week.base)
        slot = min(max(self._phase - 1, 0), N_SLOTS - 1)
        return int(week.prices[slot])

    def obs_context(self) -> ObsContext:
        """The context handed to the observation builder (and to belief providers)."""
        week = self._weeks[-1]
        price = self._current_price()
        ctx = ObsContext(
            obs_mode=self.obs_mode,
            level=self.level,
            phase=self._phase,
            week_index=self._week_index,
            n_weeks=self.n_weeks,
            base=int(week.base),
            price_ratio=price / week.base,
            held=int(self._held),
            bells=float(self._bells),
            budget=float(self.B0),
            history_ratios=self._history_ratios.copy(),
            history_mask=self._history_mask.copy(),
            prev_week_ratios=self._prev_week_ratios.copy(),
            true_pattern=int(week.pattern) if self.obs_mode == "pattern_known" else None,
        )
        if self._belief_provider is not None:
            belief, expected_future_max = self._belief_provider(ctx)
            ctx = replace(
                ctx,
                belief=np.asarray(belief, dtype=np.float64).reshape(-1),
                expected_future_max=float(expected_future_max),
            )
        return ctx

    def _observation(self) -> np.ndarray:
        return obs_module.build_observation(self.obs_context())

    def _info(
        self,
        *,
        last_action: int | None = None,
        last_price: int | None = None,
        last_delta_bells: int | None = None,
        finished_week: dict | None = None,
    ) -> dict:
        week = self._weeks[-1]
        price = self._current_price()
        state = {
            "phase": int(self._phase),
            "slot": int(self._phase - 1) if 1 <= self._phase <= N_SLOTS else None,
            "week_index": int(self._week_index),
            "n_weeks": int(self.n_weeks),
            "base": int(week.base),
            "price": int(price),
            "price_ratio": float(price / week.base),
            "held": int(self._held),
            "bells": int(self._bells),
            "week_start_bells": int(self._week_start_bells),
            "history_ratios": self._history_ratios.copy(),
            "history_mask": self._history_mask.copy(),
            "prev_week_ratios": self._prev_week_ratios.copy(),
        }
        #: ``privileged`` holds information no agent may use. It exists so that
        #: the hindsight upper bound (``turnip.baselines.hindsight``) can cheat
        #: explicitly, and so that tests can assert on the hidden truth.
        privileged = {
            "week_pattern": int(week.pattern),
            "week_prices": week.prices.copy(),
            "pattern_chain": [int(w.pattern) for w in self._weeks],
        }
        info = {
            "state": state,
            "privileged": privileged,
            "last_action": last_action,
            "last_price": last_price,
            "last_delta_bells": last_delta_bells,
            "week_index": int(self._week_index),
            "phase": int(self._phase),
        }
        if finished_week is not None:
            info["finished_week"] = finished_week
        return info

    # ------------------------------------------------------------------ #
    # Episode bookkeeping (for evaluation and plotting)
    # ------------------------------------------------------------------ #
    @property
    def week_log(self) -> list[dict]:
        """Per-week records of the current (or last finished) episode."""
        return list(self._week_log)

    def episode_summary(self) -> dict:
        """Aggregate numbers of the current episode."""
        records = self._week_log
        total_profit = sum(int(r["profit"]) for r in records)
        bought = sum(int(r["bought"]) for r in records)
        spent = sum(int(r["spent"]) for r in records)
        return {
            "n_weeks": len(records),
            "patterns": [int(r["pattern"]) for r in records],
            "total_profit": int(total_profit),
            "total_bought": int(bought),
            "total_spent": int(spent),
            "total_spoiled": int(sum(int(r["spoiled"]) for r in records)),
            "final_wealth": int(self._bells),
            "income_total": int(self.weekly_income * max(self.n_weeks - 1, 0)),
            "weekly": records,
        }
