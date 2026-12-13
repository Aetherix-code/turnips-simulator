"""Simple, non-learning baselines.

These exist to (a) provide the lower and upper bounds of the comparison,
(b) validate the whole pipeline (environment -> rollout -> metrics) before any
learning algorithm is written, and (c) give the report's expected ordering

    random < best fixed sale slot < threshold rule <= Bayesian < hindsight

(spec section 4.4). None of them learns anything.
"""

from turnip.baselines.fixed_slot import FixedSlotPolicy, best_fixed_slot
from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.random_policy import RandomPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.bayes.policy import BayesianPolicy

__all__ = [
    "BayesianPolicy",
    "FixedSlotPolicy",
    "HindsightPolicy",
    "RandomPolicy",
    "ThresholdPolicy",
    "best_fixed_slot",
    "default_policy_factories",
]


def default_policy_factories(
    *,
    slots: tuple[int, ...] = tuple(range(12)),
    thresholds: tuple[float, ...] = (1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0),
    seed: int = 0,
) -> dict:
    """A ready-to-run suite: random, the 12 fixed sale slots, a threshold grid, hindsight."""
    factories: dict = {"random": lambda: RandomPolicy(seed=seed)}
    for slot in slots:
        factories[f"fixed_slot_{slot:02d}"] = lambda s=slot: FixedSlotPolicy(slot=s)
    for theta in thresholds:
        key = f"threshold_{theta:.2f}"
        factories[key] = lambda t=theta: ThresholdPolicy(theta=t)
    factories["hindsight"] = lambda: HindsightPolicy()
    return factories
