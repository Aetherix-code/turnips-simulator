"""Fitted backward induction for the selling decision (approximate DP).

The Bayesian B1 rule sells when ``price >= kappa * E[max of later prices]``.
That is a heuristic: the expected later maximum is an upper bound on what the
best stopping rule can collect, and ``kappa`` patches the gap with one number
per level. This module replaces that single number by a learned continuation
value, using the backward-induction recipe of the dynamic-programming
lectures with regression in the place of a table (Longstaff and Schwartz).

For one week, selling everything is an optimal-stopping problem over the
twelve slots. Working from Saturday afternoon back to Monday morning, the
value of waiting after slot ``t`` is ``C_t(x_t) = E[price at the stopping slot
chosen from t + 1 | x_t]``, where ``x_t`` is what the agent knows at slot
``t``. ``C_t`` is fitted by ridge regression on simulated weeks. The learned
rule sells when ``price_t >= C_t(x_t)``.

The features use only public information: the current price and the best
price so far (both as ratios to Sunday's base), the Bayesian posterior over
the four patterns, and the filter's expected maximum of the later slots. The
true pattern and the future prices are never read.

The rule is evaluated by the same environments and the same Bayesian filter
as B1, so the comparison isolates the stopping rule. It is an approximation:
regression error and the Monte Carlo forecast both enter, and nothing here
proves optimality.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from turnip.bayes.filter import BayesianFilter
from turnip.bayes.policy import FULL, WAIT, BayesianPolicy
from turnip.bayes.prediction import forecast_remaining
from turnip.eval_sets import EvalSet
from turnip.price_generator import N_PATTERNS, N_SLOTS

N_BASE_FEATURES = 3 + N_PATTERNS  # price, best so far, posterior(4), later max
N_DECISION_SLOTS = N_SLOTS - 1  # Saturday afternoon is forced, not a decision


def raw_features(
    price_ratio: float,
    best_ratio: float,
    posterior: np.ndarray,
    expected_max_ratio: float,
) -> np.ndarray:
    """The public features at one slot, before polynomial expansion."""
    return np.concatenate(
        [[price_ratio, best_ratio], posterior, [expected_max_ratio]]
    ).astype(np.float64)


def expand(raw: np.ndarray) -> np.ndarray:
    """Constant, linear and pairwise-product terms of ``raw`` (last axis)."""
    raw = np.asarray(raw, dtype=np.float64)
    n = raw.shape[-1]
    columns = [np.ones(raw.shape[:-1] + (1,)), raw]
    for i in range(n):
        for j in range(i, n):
            columns.append((raw[..., i] * raw[..., j])[..., None])
    return np.concatenate(columns, axis=-1)


def _collect_chunk(
    args: tuple[np.ndarray, np.ndarray, int, int, bool],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features for a block of episodes. Returns (features, ratios, valid)."""
    prices, bases, n_traj, seed, propagate = args
    rng = np.random.default_rng(seed)
    n_episodes, n_weeks, _ = prices.shape
    feats = np.zeros((n_episodes * n_weeks, N_DECISION_SLOTS, N_BASE_FEATURES))
    ratios = np.zeros((n_episodes * n_weeks, N_SLOTS))
    valid = np.ones((n_episodes * n_weeks, N_DECISION_SLOTS), dtype=bool)
    row = 0
    for episode in range(n_episodes):
        filt: BayesianFilter | None = None
        for week in range(n_weeks):
            base = int(bases[episode, week])
            if (
                filt is not None
                and propagate
                and filt.next_slot == N_SLOTS
                and not filt.impossible
            ):
                filt.advance_week(base)
            else:
                filt = BayesianFilter(base)
            best = 0.0
            for slot in range(N_SLOTS):
                price = int(prices[episode, week, slot])
                ratio = price / base
                ratios[row, slot] = ratio
                filt.observe(slot, price)
                best = max(best, ratio)
                if slot == N_SLOTS - 1:
                    break
                if filt.impossible:
                    valid[row, slot] = False
                    continue
                forecast = forecast_remaining(filt, n_traj, rng=rng)
                later = (
                    0.0
                    if forecast.expected_maximum is None
                    else float(forecast.expected_maximum) / base
                )
                feats[row, slot] = raw_features(
                    ratio, best, filt.pattern_posterior(), later
                )
            row += 1
    return feats, ratios, valid


def collect(
    eval_set: EvalSet,
    *,
    n_trajectories: int = 64,
    seed: int = 0,
    workers: int = 1,
    propagate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate public features along every week of ``eval_set``."""
    n = eval_set.n_episodes
    parts = max(1, min(int(workers) * 4, n))
    bounds = np.linspace(0, n, parts + 1).astype(int)
    jobs = [
        (
            eval_set.prices[a:b],
            eval_set.bases[a:b],
            int(n_trajectories),
            int(seed) + index,
            bool(propagate),
        )
        for index, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
        if b > a
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(_collect_chunk, jobs))
    else:
        results = [_collect_chunk(job) for job in jobs]
    feats = np.concatenate([r[0] for r in results])
    ratios = np.concatenate([r[1] for r in results])
    valid = np.concatenate([r[2] for r in results])
    return feats, ratios, valid


@dataclass
class ContinuationModel:
    """Ridge coefficients of the continuation value, one set per slot."""

    coefficients: np.ndarray  # (N_DECISION_SLOTS, n_terms)
    mean: np.ndarray  # (N_DECISION_SLOTS, N_BASE_FEATURES)
    scale: np.ndarray  # (N_DECISION_SLOTS, N_BASE_FEATURES)
    n_trajectories: int
    ridge: float

    def value(self, slot: int, raw: np.ndarray) -> float:
        """Predicted value (ratio to base) of waiting after ``slot``."""
        z = (raw - self.mean[slot]) / self.scale[slot]
        return float(expand(z) @ self.coefficients[slot])

    def to_json(self) -> dict[str, object]:
        return {
            "coefficients": self.coefficients.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "n_trajectories": self.n_trajectories,
            "ridge": self.ridge,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ContinuationModel:
        return cls(
            coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            n_trajectories=int(payload["n_trajectories"]),  # type: ignore[arg-type]
            ridge=float(payload["ridge"]),  # type: ignore[arg-type]
        )


def fit_backward(
    feats: np.ndarray,
    ratios: np.ndarray,
    valid: np.ndarray,
    *,
    n_trajectories: int,
    ridge: float = 1.0,
) -> ContinuationModel:
    """Backward induction with a ridge regression for every slot.

    ``stop_value`` holds, for every simulated week, the price ratio collected
    by the rule fitted so far when the week is continued past the current slot.
    It starts as the forced Saturday-afternoon price and is updated slot by
    slot from Friday back to Monday morning.
    """
    n_rows = feats.shape[0]
    n_terms = expand(np.zeros(N_BASE_FEATURES)).shape[0]
    coefficients = np.zeros((N_DECISION_SLOTS, n_terms))
    mean = np.zeros((N_DECISION_SLOTS, N_BASE_FEATURES))
    scale = np.ones((N_DECISION_SLOTS, N_BASE_FEATURES))
    stop_value = ratios[:, N_SLOTS - 1].copy()
    for slot in range(N_DECISION_SLOTS - 1, -1, -1):
        ok = valid[:, slot]
        x = feats[ok, slot]
        mean[slot] = x.mean(axis=0)
        scale[slot] = np.maximum(x.std(axis=0), 1e-6)
        design = expand((x - mean[slot]) / scale[slot])
        target = stop_value[ok]
        gram = design.T @ design + ridge * np.eye(n_terms)
        gram[0, 0] -= ridge  # do not shrink the constant
        coefficients[slot] = np.linalg.solve(gram, design.T @ target)
        continuation = np.full(n_rows, np.inf)
        continuation[ok] = design @ coefficients[slot]
        sell_now = ratios[:, slot] >= continuation
        # Weeks with no posterior mass use the public ratio rule instead.
        stop_value = np.where(sell_now & ok, ratios[:, slot], stop_value)
    return ContinuationModel(
        coefficients=coefficients,
        mean=mean,
        scale=scale,
        n_trajectories=int(n_trajectories),
        ridge=float(ridge),
    )


class FittedDPPolicy(BayesianPolicy):
    """Sell when the price reaches the fitted continuation value.

    Everything except the sell/wait test is inherited from B1: the filter, the
    handling of impossible prices, the carry-over across weeks and the full
    purchase on Sunday.
    """

    def __init__(self, model: ContinuationModel, **kwargs: object) -> None:
        kwargs.setdefault("n_trajectories", model.n_trajectories)
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.model = model
        self.name = "fitted_dp"
        self._best_ratio = 0.0

    def _open_week_state(self) -> None:
        super()._open_week_state()
        self._best_ratio = 0.0

    def _bayes_action(self, price: int) -> int:
        filt = self._require_filter()
        rng = self._rng
        if rng is None:
            raise RuntimeError("reset() must be called before act()")
        slot = filt.next_slot - 1
        base = filt.base
        ratio = price / base
        self._best_ratio = max(self._best_ratio, ratio)
        self.stats.prediction_calls += 1
        forecast = forecast_remaining(filt, self.model.n_trajectories, rng=rng)
        later = (
            0.0
            if forecast.expected_maximum is None
            else float(forecast.expected_maximum) / base
        )
        raw = raw_features(ratio, self._best_ratio, filt.pattern_posterior(), later)
        return FULL if ratio >= self.model.value(slot, raw) else WAIT


__all__ = [
    "ContinuationModel",
    "FittedDPPolicy",
    "collect",
    "expand",
    "fit_backward",
    "raw_features",
]

