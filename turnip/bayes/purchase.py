"""Sunday purchase sizing for the one-week B1 selling rule.

This is a one-week approximation, not a multi-week optimization and not
Bayesian B2. On Sunday the pattern prior and the public base price define the
predictive distribution of the twelve selling prices. Each candidate action
buys ``(bells * action) // (4 * base)`` turnips, the same integer quantity the
environment buys. The trading outcome of that quantity is the profit of the
existing B1 rule on one simulated week.

The objective is the mean of that profit in bells. It is the risk-neutral
objective. It is not ``E[log]`` and it adds no risk penalty. Unspent cash is
not profit; it remains cash. Because the week's profit equals end-of-week
wealth minus the cash available on Sunday, both rankings select the same
action.

B1 sells the whole holding or nothing, and the comparison does not depend on
how many turnips were bought. The simulator therefore draws one set of price
trajectories and decides each trajectory's sell slot once. Every purchase
action is scored on those same sell prices. A simulated decision at a slot
observes only that slot's price and then, when the posterior still has mass,
samples later prices from the filter. It does not read the rest of the
simulated trajectory.

The quantity enters the profit linearly. A larger purchase has a higher
estimated profit when the mean sale is above the base price, and a lower one
when the mean sale is below it. A smaller quantity is therefore not selected
while the expected margin is positive. When several actions share the best
estimate, the smallest action index is kept. Equal integer quantities are one
such tie, and the environment buys the same number of turnips for each of them.

Hypothetical filters and the purchase generator are separate from the live
filter and from the generator used for real selling forecasts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from turnip.bayes.filter import BayesianFilter
from turnip.bayes.prediction import FutureForecast, forecast_remaining, sample_futures
from turnip.price_generator import N_PATTERNS, N_SLOTS

N_PURCHASE_ACTIONS = 5
Forecast = Callable[..., FutureForecast]


@dataclass(frozen=True, slots=True)
class PurchaseEvaluation:
    """One Sunday action scored on the shared simulated weeks."""

    action: int
    quantity: int
    spent: int
    expected_profit: float


@dataclass(frozen=True, slots=True)
class PurchaseDecision:
    """Selected Sunday action and the five estimated profits.

    ``objective`` is mean trading profit in bells over the simulated week.
    ``horizon`` records that later weeks are not valued.
    """

    action: int
    evaluations: tuple[PurchaseEvaluation, ...]
    objective: str = "expected_trading_profit"
    horizon: str = "one_week"


def purchase_quantity(bells: int, base: int, action: int) -> int:
    """Turnips bought by a Sunday action, matching ``TurnipEnv`` integer arithmetic."""
    bells = _as_nonnegative_int(bells, "bells")
    base = _as_positive_int(base, "base")
    action = _as_action(action)
    if bells <= 0:
        return 0
    return (bells * action) // (4 * base)


def evaluate_sunday_purchases(
    filt: BayesianFilter,
    bells: int,
    *,
    kappa: float,
    n_outer: int,
    n_inner: int,
    rng: np.random.Generator | int,
    forecast: Forecast = forecast_remaining,
    trajectories: np.ndarray | None = None,
) -> PurchaseDecision:
    """Score all five Sunday actions and return the best one.

    ``n_outer`` is the number of simulated weeks. ``n_inner`` is the number of
    B1 forecast trajectories at each simulated selling decision. ``rng`` is a
    seed or a generator used only for these hypothetical draws. ``trajectories``,
    when given, replaces the outer sample; its shape is ``(n_outer, 12)``.

    The live ``filt`` is read and not updated. A zero-mass prior is not given
    invented probability: sampling raises, as ``sample_futures`` already does.
    """
    if float(kappa) <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    bells = _as_nonnegative_int(bells, "bells")
    n_outer = _as_positive_int(n_outer, "n_outer")
    n_inner = _as_positive_int(n_inner, "n_inner")
    if filt.next_slot != 0:
        raise ValueError(
            "purchase sizing uses Sunday's pattern prior, "
            f"but the filter has already recorded slot {filt.next_slot}"
        )
    quantities = tuple(purchase_quantity(bells, filt.base, action) for action in range(N_PURCHASE_ACTIONS))
    if all(quantity == 0 for quantity in quantities):
        evaluations = tuple(
            PurchaseEvaluation(action, 0, 0, 0.0) for action in range(N_PURCHASE_ACTIONS)
        )
        return PurchaseDecision(action=0, evaluations=evaluations)

    if trajectories is None:
        generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        paths = sample_futures(filt, n_outer, rng=generator)
    else:
        generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        paths = np.asarray(trajectories)
        if paths.ndim != 2 or paths.shape != (n_outer, N_SLOTS):
            raise ValueError(
                f"trajectories must have shape ({n_outer}, {N_SLOTS}), got {paths.shape}"
            )
    prior = filt.pattern_posterior().copy()
    if prior.shape != (N_PATTERNS,) or float(prior.sum()) <= 0.0:
        raise ValueError("Sunday's pattern prior has no probability mass")
    sell_prices = np.empty(paths.shape[0], dtype=np.int64)
    for index in range(paths.shape[0]):
        sell_prices[index] = _b1_sell_price(
            paths[index],
            base=filt.base,
            kappa=float(kappa),
            pattern_prior=prior,
            spacing=filt.spacing,
            n_inner=n_inner,
            rng=generator,
            forecast=forecast,
        )
    mean_gap = float((sell_prices.astype(np.float64) - filt.base).mean())
    evaluations = tuple(
        PurchaseEvaluation(
            action,
            quantity,
            quantity * filt.base,
            float(quantity) * mean_gap,
        )
        for action, quantity in enumerate(quantities)
    )
    selected = max(range(N_PURCHASE_ACTIONS), key=lambda action: evaluations[action].expected_profit)
    return PurchaseDecision(action=selected, evaluations=evaluations)


def _b1_sell_price(
    prices: np.ndarray,
    *,
    base: int,
    kappa: float,
    pattern_prior: np.ndarray,
    spacing: float,
    n_inner: int,
    rng: np.random.Generator,
    forecast: Forecast,
) -> int:
    """Sell slot chosen by B1 when each price arrives only at its own slot."""
    simulated = BayesianFilter(base, pattern_prior, spacing=spacing)
    for slot in range(N_SLOTS):
        price = int(prices[slot])
        if slot == N_SLOTS - 1:
            return price
        simulated.observe(slot, price)
        if simulated.impossible:
            if price >= kappa * base:
                return price
            continue
        prediction = forecast(simulated, n_inner, rng=rng)
        future_max = prediction.expected_maximum
        if future_max is None or price >= kappa * float(future_max):
            return price
    raise RuntimeError("simulated B1 reached the end of the week without a sale")


def _as_action(action: int) -> int:
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise ValueError("action must be an integer")
    value = int(action)
    if not 0 <= value < N_PURCHASE_ACTIONS:
        raise ValueError(f"action must be in 0..{N_PURCHASE_ACTIONS - 1}, got {value}")
    return value


def _as_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


def _as_nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative, got {number}")
    return number
