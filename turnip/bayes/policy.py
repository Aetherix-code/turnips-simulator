"""Heuristic Bayesian selling rule (B1).

This is not a proven optimal stopping rule. On Sunday it buys the full budget,
unless ``purchase_sizing`` is set and the episode has more than one week. That
option scores all five purchase fractions by the one-week expected profit of
this same selling rule and keeps the full-budget action available for
comparison. On each selling slot it records that public price
once, then sells everything if the price is at least ``kappa`` times the
expected maximum of the strictly later slots. Saturday afternoon sells any
remaining inventory without a forecast. An empty inventory waits.

The forecast comes from :func:`turnip.bayes.prediction.forecast_remaining`.
The policy never reads a price the environment has not yet offered. It reads the
pattern id from ``info["privileged"]`` only with ``known_pattern=True``, the L0
reference, where the level reveals that id to every agent.

A zero posterior is left at zero mass. From that slot through the end of the
week the policy does not sample futures and does not rebuild the distribution.
It sells all remaining inventory when ``price >= kappa * base``, and it sells
whatever remains on Saturday afternoon. Earlier slots below that public ratio
wait. Each transition into the zero posterior increments
``stats.zero_posterior_events`` once. This within-week fallback does not
invent a replacement distribution.

The next week is a separate decision. A completed week whose posterior still
has mass is handed to ``BayesianFilter.advance_week``: the pattern posterior
goes through the existing transition, the new public base price replaces the
old one, and every configuration-specific latent is cleared. A completed week
whose posterior has no mass cannot be propagated. That next week starts from
the stationary pattern prior, and ``stats.stationary_recoveries`` increments
once. The stationary prior is the distribution used when the previous pattern
is unknown. It is not a uniform fill-in of the zero posterior.

The first week after ``reset`` also starts from the stationary prior.
``reset`` drops the previous episode's posterior and does not propagate it.
``propagate_across_weeks`` defaults to true. Set it false to start every week
from that same stationary prior and skip ``advance_week``.
``stats`` is cumulative across ``reset``. Pass one object into every policy
the rollout constructs when a total over episodes is needed. The prediction
generator is reseeded from ``seed`` at the start of every week, so the same
public prices and the same seed produce the same decisions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from turnip.bayes.decreasing import DEFAULT_GRID_SPACING
from turnip.bayes.filter import BayesianFilter
from turnip.bayes.prediction import FutureForecast, forecast_remaining
from turnip.bayes.purchase import PurchaseDecision, evaluate_sunday_purchases
from turnip.policy import state_of
from turnip.price_generator import N_PATTERNS, N_SLOTS

WAIT = 0
FULL = 4

Forecast = Callable[..., FutureForecast]


@dataclass
class BayesianPolicyStats:
    """Counts accumulated by one or more policy instances."""

    zero_posterior_events: int = 0
    prediction_calls: int = 0
    prior_propagations: int = 0
    stationary_recoveries: int = 0


class BayesianPolicy:
    """B1: sell all when ``price >= kappa * E[maximum of later slots]``.

    Parameters
    ----------
    kappa
        Provisional default ``0.9``. The comparison uses the raw selling price
        and the expected future maximum in bells, not a ratio to Sunday's base.
    n_trajectories
        Monte Carlo paths for each forecast. Provisional default ``512``.
    seed
        Reseeded at every week so successive episodes stay reproducible.
    spacing
        Bin width forwarded to the filter. The default is the filter's own.
    stats
        Optional shared counters. A new object is created when omitted.
    forecast
        Replacement for ``forecast_remaining``, used by tests and by the
        hypothetical selling decisions inside purchase sizing.
    purchase_sizing
        When true, a multi-week episode chooses the Sunday fraction with the
        highest one-week expected B1 profit. A one-week episode still buys
        the full budget. False keeps that full-budget action on every level.
    n_purchase_trajectories
        Simulated weeks used for one Sunday decision. Provisional.
    n_purchase_inner
        Forecast trajectories inside each simulated selling decision.
        Provisional, and separate from ``n_trajectories``.
    purchase_seed
        Reseeded for every Sunday sizing call so the draw does not consume
        the live selling generator.
    propagate_across_weeks
        When true, a completed week with a usable posterior is passed to
        ``BayesianFilter.advance_week``. When false, every week starts from
        the stationary pattern prior. The default is true.
    """

    def __init__(
        self,
        *,
        kappa: float = 0.9,
        n_trajectories: int = 512,
        seed: int = 0,
        spacing: float = DEFAULT_GRID_SPACING,
        stats: BayesianPolicyStats | None = None,
        forecast: Forecast = forecast_remaining,
        purchase_sizing: bool = False,
        n_purchase_trajectories: int = 16,
        n_purchase_inner: int = 32,
        purchase_seed: int = 0,
        propagate_across_weeks: bool = True,
        known_pattern: bool = False,
    ) -> None:
        if float(kappa) <= 0.0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if isinstance(n_trajectories, bool) or not isinstance(n_trajectories, (int, np.integer)):
            raise ValueError("n_trajectories must be an integer")
        if int(n_trajectories) < 1:
            raise ValueError(f"n_trajectories must be positive, got {n_trajectories}")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if not isinstance(purchase_sizing, bool):
            raise ValueError("purchase_sizing must be a bool")
        if isinstance(n_purchase_trajectories, bool) or not isinstance(
            n_purchase_trajectories, (int, np.integer)
        ):
            raise ValueError("n_purchase_trajectories must be an integer")
        if int(n_purchase_trajectories) < 1:
            raise ValueError(
                f"n_purchase_trajectories must be positive, got {n_purchase_trajectories}"
            )
        if isinstance(n_purchase_inner, bool) or not isinstance(n_purchase_inner, (int, np.integer)):
            raise ValueError("n_purchase_inner must be an integer")
        if int(n_purchase_inner) < 1:
            raise ValueError(f"n_purchase_inner must be positive, got {n_purchase_inner}")
        if isinstance(purchase_seed, bool) or not isinstance(purchase_seed, (int, np.integer)):
            raise ValueError("purchase_seed must be an integer")
        if not isinstance(propagate_across_weeks, bool):
            raise ValueError("propagate_across_weeks must be a bool")
        self.kappa = float(kappa)
        self.n_trajectories = int(n_trajectories)
        self.seed = int(seed)
        self.spacing = float(spacing)
        self.stats = BayesianPolicyStats() if stats is None else stats
        self._forecast = forecast
        self.purchase_sizing = purchase_sizing
        self.n_purchase_trajectories = int(n_purchase_trajectories)
        self.n_purchase_inner = int(n_purchase_inner)
        self.purchase_seed = int(purchase_seed)
        self.propagate_across_weeks = propagate_across_weeks
        self.known_pattern = bool(known_pattern)
        self.name = f"bayesian_b1_{self.kappa:.2f}"
        self._filter: BayesianFilter | None = None
        self._rng: np.random.Generator | None = None
        self._fallback = False
        self._decided_slot: int | None = None
        self._decided_action = WAIT
        self.last_purchase: PurchaseDecision | None = None

    @property
    def zero_posterior_events(self) -> int:
        return self.stats.zero_posterior_events

    @property
    def prediction_calls(self) -> int:
        return self.stats.prediction_calls

    @property
    def prior_propagations(self) -> int:
        return self.stats.prior_propagations

    @property
    def stationary_recoveries(self) -> int:
        return self.stats.stationary_recoveries

    def reset(self, info: Mapping[str, object]) -> None:
        """Start an independent episode from Sunday's public base price.

        The previous episode's posterior is discarded. It is not propagated.
        """
        prior = None
        if self.known_pattern:
            # L0 only: the level reveals the pattern to every agent, so the
            # reference gets the same information and nothing about prices.
            if int(state_of(info)["n_weeks"]) != 1:  # type: ignore[arg-type]
                raise ValueError("known_pattern is defined for one-week episodes only")
            prior = np.eye(N_PATTERNS)[int(info["privileged"]["week_pattern"])]  # type: ignore[index]
        self._start_week(int(state_of(info)["base"]), prior)  # type: ignore[arg-type]

    def act(self, obs: np.ndarray, info: Mapping[str, object]) -> int:
        """Choose a public action. Selling returns 0 or 4.

        Sunday returns 4, or the sized fraction when purchase sizing applies.
        """
        del obs
        state = state_of(info)
        phase = int(state["phase"])  # type: ignore[arg-type]
        base = int(state["base"])  # type: ignore[arg-type]
        if phase == 0:
            self._ensure_fresh_week(base)
            n_weeks = int(state["n_weeks"])  # type: ignore[arg-type]
            if self.purchase_sizing and n_weeks > 1:
                return self._choose_purchase(int(state["bells"]))  # type: ignore[arg-type]
            self.last_purchase = None
            return FULL

        slot = phase - 1
        if not 0 <= slot < N_SLOTS:
            raise ValueError(f"selling phase must be in 1..{N_SLOTS}, got {phase}")
        if self._decided_slot == slot:
            return self._decided_action

        self._observe_slot(slot, int(state["price"]))  # type: ignore[arg-type]
        held = int(state["held"])  # type: ignore[arg-type]
        if held <= 0:
            action = WAIT
        elif slot == N_SLOTS - 1:
            action = FULL
        elif self._fallback:
            action = self._fallback_action(int(state["price"]), base)  # type: ignore[arg-type]
        else:
            action = self._bayes_action(int(state["price"]))  # type: ignore[arg-type]
        self._decided_slot = slot
        self._decided_action = action
        return action

    def _ensure_fresh_week(self, base: int) -> None:
        filt = self._filter
        if filt is None or filt.next_slot == 0:
            if filt is None or filt.base != base or self._fallback:
                self._start_week(base)
            return
        if filt.next_slot != N_SLOTS:
            raise RuntimeError(
                f"the next week starts before selling slot {filt.next_slot} was recorded"
            )
        if not self.propagate_across_weeks:
            self._start_week(base)
            return
        if self._fallback or filt.impossible:
            self.stats.stationary_recoveries += 1
            self._start_week(base)
            return
        filt.advance_week(base)
        self._open_week_state()
        self.stats.prior_propagations += 1

    def _choose_purchase(self, bells: int) -> int:
        filt = self._require_filter()
        decision = evaluate_sunday_purchases(
            filt,
            bells,
            kappa=self.kappa,
            n_outer=self.n_purchase_trajectories,
            n_inner=self.n_purchase_inner,
            rng=self.purchase_seed,
            forecast=self._forecast,
        )
        self.last_purchase = decision
        return decision.action

    def _start_week(self, base: int, pattern_prior: np.ndarray | None = None) -> None:
        self._filter = BayesianFilter(base, pattern_prior, spacing=self.spacing)
        self._open_week_state()
        self.last_purchase = None

    def _open_week_state(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._fallback = False
        self._decided_slot = None
        self._decided_action = WAIT

    def _observe_slot(self, slot: int, price: int) -> None:
        filt = self._require_filter()
        if filt.next_slot == slot + 1:
            return
        if filt.next_slot != slot:
            raise RuntimeError(
                f"expected to record selling slot {filt.next_slot}, received {slot}"
            )
        already_fallback = self._fallback
        filt.observe(slot, price)
        if filt.impossible and not already_fallback:
            self._fallback = True
            self.stats.zero_posterior_events += 1

    def _bayes_action(self, price: int) -> int:
        filt = self._require_filter()
        rng = self._rng
        if rng is None:
            raise RuntimeError("reset() must be called before act()")
        self.stats.prediction_calls += 1
        forecast = self._forecast(filt, self.n_trajectories, rng=rng)
        future_max = forecast.expected_maximum
        if future_max is None or price >= self.kappa * future_max:
            return FULL
        return WAIT

    def _fallback_action(self, price: int, base: int) -> int:
        """Public ratio rule used only while the posterior has no mass."""
        if price >= self.kappa * base:
            return FULL
        return WAIT

    def _require_filter(self) -> BayesianFilter:
        if self._filter is None:
            raise RuntimeError("reset() must be called before act()")
        return self._filter
