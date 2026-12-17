"""Belief observation provider for the ``obs_mode="belief"`` ablation.

The provider receives the same public :class:`~turnip.obs.ObsContext` as the
other observation modes. It runs the Bayesian filter on the prices that are
already known and returns two observable quantities:

* the posterior over the four patterns;
* the Monte Carlo expected maximum of the remaining selling prices.

It never reads the true pattern, the privileged future prices, or the week's
latent configuration. The expected maximum is drawn from the filter posterior
only, exactly like the Bayesian B1 policy.

Known limitation of the saved belief ablations: the first implementation
returned the forecast maximum in price units, while ``observation`` expected a
ratio and clipped the feature to its upper bound. The saved models therefore
trained with a nearly constant expected-maximum feature and primarily test the
four-pattern posterior. A corrected future run should divide the forecast by
``base`` and retrain those ablations.
"""

from __future__ import annotations

import numpy as np

from turnip.bayes.filter import DEFAULT_GRID_SPACING, BayesianFilter
from turnip.bayes.prediction import forecast_remaining
from turnip.obs import ObsContext
from turnip.price_generator import N_SLOTS


class BeliefObservationProvider:
    """Callable returning ``(pattern_posterior, expected_future_max)``.

    One provider belongs to one environment. It keeps the filter across weeks
    when ``propagate_across_weeks`` is true and resets it at the start of each
    episode. ``n_trajectories`` is deliberately smaller than the 512 used by
    the Bayesian policy: the ablation tests whether a *belief feature* helps
    the RL agents, not whether a high-precision forecast helps.
    """

    def __init__(
        self,
        *,
        n_trajectories: int = 32,
        seed: int = 0,
        spacing: float = DEFAULT_GRID_SPACING,
        propagate_across_weeks: bool = True,
    ) -> None:
        if int(n_trajectories) < 1:
            raise ValueError(f"n_trajectories must be positive, got {n_trajectories}")
        self.n_trajectories = int(n_trajectories)
        self.seed = int(seed)
        self.spacing = float(spacing)
        self.propagate_across_weeks = bool(propagate_across_weeks)
        self._rng = np.random.default_rng(self.seed)
        self._filter: BayesianFilter | None = None
        self._week_index: int | None = None
        self._last_key: tuple | None = None
        self._last_result: tuple[np.ndarray, float] | None = None

    def _new_filter(self, base: int) -> BayesianFilter:
        self._filter = BayesianFilter(base, spacing=self.spacing)
        return self._filter

    def _observe_to_current(self, ctx: ObsContext, base: int, price: int) -> None:
        filt = self._filter
        if filt is None or not 1 <= ctx.phase <= N_SLOTS:
            return
        current_slot = ctx.phase - 1
        while filt.next_slot <= current_slot:
            slot = filt.next_slot
            if slot == current_slot:
                observed = price
            else:
                ratio = float(ctx.history_ratios[slot])
                observed = int(round(ratio * base))
            filt.observe(slot, observed)

    def __call__(self, ctx: ObsContext) -> tuple[np.ndarray, float]:
        base = int(ctx.base)
        price = int(round(float(ctx.price_ratio) * base))
        observed_history = tuple(
            round(float(value), 8)
            for value, mask in zip(ctx.history_ratios, ctx.history_mask, strict=True)
            if mask
        )
        key = (
            int(ctx.week_index),
            int(ctx.phase),
            base,
            price,
            observed_history,
            tuple(round(float(value), 8) for value in ctx.prev_week_ratios),
        )
        if self._last_key == key and self._last_result is not None:
            return self._last_result

        fresh_episode = int(ctx.week_index) == 0 and int(ctx.phase) == 0
        if fresh_episode:
            self._new_filter(base)
        elif self._filter is None or self._week_index != int(ctx.week_index):
            filt = self._filter
            if (
                filt is not None
                and filt.next_slot == N_SLOTS
                and not filt.impossible
                and self.propagate_across_weeks
            ):
                filt.advance_week(base)
            else:
                self._new_filter(base)
        elif self._filter.base != base:
            # A mid-week observation for a different base should not happen;
            # resetting is safer than conditioning on an incompatible week.
            self._new_filter(base)
        self._week_index = int(ctx.week_index)
        filt = self._filter
        assert filt is not None  # for type checkers
        self._observe_to_current(ctx, base, price)

        belief = filt.pattern_posterior()
        if filt.impossible:
            expected = 0.0
        else:
            forecast = forecast_remaining(
                filt, self.n_trajectories, rng=self._rng
            )
            expected = (
                0.0
                if forecast.expected_maximum is None
                else float(forecast.expected_maximum)
            )
        result = (belief, expected)
        self._last_key = key
        self._last_result = result
        return result


__all__ = ["BeliefObservationProvider"]
