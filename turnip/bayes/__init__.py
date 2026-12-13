"""Bayesian filter and conditional samples of the remaining selling prices.

Configuration priors, uniform price likelihoods, decreasing-phase grids, and the
shared small-spike peak scale are combined by ``BayesianFilter`` as selling
prices arrive. An observation that every configuration rules out leaves the
posterior at zero mass; it is not replaced by a uniform distribution.

``sample_futures`` draws the slots the filter has not seen. ``BayesianPolicy``
is the heuristic B1 selling rule. It does not tune a threshold. L2 purchase
sizing is optional and scores one simulated week of this same rule; it is not
a multi-week value function. Inside one episode, a completed week's pattern posterior is
propagated with ``BayesianFilter.advance_week``. A zero posterior stays zero
during that week and is not propagated; the following week returns to the
stationary prior. The small-spike peak distribution covers only the three
prices that share the peak scale.
"""

from turnip.bayes.configurations import (
    MarketConfiguration,
    Phase,
    conditional_configuration_prior,
    configuration_prior,
    configurations,
    initial_configuration_prior,
    initial_pattern_prior,
    propagate_pattern_prior,
)
from turnip.bayes.decreasing import (
    COMMON_DECREMENT,
    DECREASING_RATE_INTERVAL,
    DEFAULT_GRID_SPACING,
    FLUCTUATING_DECREMENT,
    FLUCTUATING_RATE_INTERVAL,
    LARGE_SPIKE_RATE_INTERVAL,
    SMALL_SPIKE_RATE_INTERVAL,
    DecreasingRateDistribution,
    decreasing_pattern_prior,
    fluctuating_decreasing_prior,
    initial_decreasing_distribution,
    large_spike_decreasing_prior,
    small_spike_decreasing_prior,
)
from turnip.bayes.filter import BayesianFilter, LatentView
from turnip.bayes.likelihood import spec_multiplier_interval, uniform_price_likelihood
from turnip.bayes.policy import BayesianPolicy, BayesianPolicyStats
from turnip.bayes.prediction import (
    FutureForecast,
    expected_maximum,
    expected_remaining_prices,
    forecast_remaining,
    maximum_standard_deviation,
    sample_futures,
)
from turnip.bayes.purchase import (
    PurchaseDecision,
    PurchaseEvaluation,
    evaluate_sunday_purchases,
    purchase_quantity,
)
from turnip.bayes.small_spike import (
    PEAK_SCALE_HIGH,
    PEAK_SCALE_LOW,
    SmallSpikePeakDistribution,
    small_spike_peak_prior,
)

__all__ = [
    "COMMON_DECREMENT",
    "DEFAULT_GRID_SPACING",
    "DECREASING_RATE_INTERVAL",
    "FLUCTUATING_DECREMENT",
    "FLUCTUATING_RATE_INTERVAL",
    "LARGE_SPIKE_RATE_INTERVAL",
    "SMALL_SPIKE_RATE_INTERVAL",
    "BayesianFilter",
    "BayesianPolicy",
    "BayesianPolicyStats",
    "PurchaseDecision",
    "PurchaseEvaluation",
    "DecreasingRateDistribution",
    "FutureForecast",
    "LatentView",
    "MarketConfiguration",
    "PEAK_SCALE_HIGH",
    "PEAK_SCALE_LOW",
    "Phase",
    "conditional_configuration_prior",
    "configuration_prior",
    "configurations",
    "decreasing_pattern_prior",
    "evaluate_sunday_purchases",
    "expected_maximum",
    "expected_remaining_prices",
    "forecast_remaining",
    "fluctuating_decreasing_prior",
    "initial_configuration_prior",
    "initial_decreasing_distribution",
    "initial_pattern_prior",
    "large_spike_decreasing_prior",
    "maximum_standard_deviation",
    "propagate_pattern_prior",
    "purchase_quantity",
    "sample_futures",
    "small_spike_decreasing_prior",
    "small_spike_peak_prior",
    "SmallSpikePeakDistribution",
    "spec_multiplier_interval",
    "uniform_price_likelihood",
]
