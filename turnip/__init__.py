"""Turnip market simulator and evaluation infrastructure.

Phase 1 of the project: the environment, its observation builders, the fixed
evaluation sets, the metrics, and the simple (non-learning) baselines.
The RL agents and the Bayesian baseline are added in Phase 2; they only need
the interfaces exposed here (``TurnipEnv``, ``Policy``, ``run_policies``).
"""

from turnip.env import TurnipEnv
from turnip.price_generator import (
    PATTERN_DECREASING,
    PATTERN_FLUCTUATING,
    PATTERN_LARGE_SPIKE,
    PATTERN_NAMES,
    PATTERN_SMALL_SPIKE,
    PATTERN_TRANSITION,
    PriceGenerator,
    Week,
    gen_week,
    stationary_distribution,
)

__all__ = [
    "PATTERN_DECREASING",
    "PATTERN_FLUCTUATING",
    "PATTERN_LARGE_SPIKE",
    "PATTERN_NAMES",
    "PATTERN_SMALL_SPIKE",
    "PATTERN_TRANSITION",
    "PriceGenerator",
    "TurnipEnv",
    "Week",
    "gen_week",
    "stationary_distribution",
]

__version__ = "0.1.0"
