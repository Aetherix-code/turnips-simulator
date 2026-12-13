"""Gate 1: reproduce the reference values of the spec (sections 2.5 and 2.6).

Run with::

    python -m turnip.reference_check            # 200k weeks, ~15 s
    python -m turnip.reference_check --n-weeks 20000

The script checks three things:

1. **Distributions** — the per-slot mean price ratio, the hindsight bound, the
   share of weeks with a price of at least twice the base, the fixed-Wednesday
   rule and the best threshold rule must match the reference table (spec
   section 2.6) within ``±tol`` (default 0.02).
2. **Pattern statistics** — the transition matrix rows sum to 1 and the
   empirical pattern frequencies match the stationary distribution within
   ``±0.6`` percentage points (spec section 2.5).
3. **Environment consistency** — running the baselines through
   :class:`turnip.env.TurnipEnv` on a fixed evaluation set reproduces the
   analytic numbers computed directly from the price arrays, i.e. the
   environment, the policies and the metrics agree with the generator.

Exit code is 0 only if every check passes.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from turnip.baselines.fixed_slot import FixedSlotPolicy
from turnip.baselines.hindsight import HindsightPolicy
from turnip.baselines.threshold import ThresholdPolicy
from turnip.env import TurnipEnv
from turnip.eval_sets import build_eval_set
from turnip.metrics import add_derived_columns
from turnip.price_generator import (
    PATTERN_TRANSITION,
    PriceGenerator,
    stationary_distribution,
)
from turnip.rollout import run_policy

# Reference values, spec section 2.6 (price / base, Monday AM .. Saturday PM).
EXPECTED_SLOT_RATIOS: tuple[float, ...] = (
    0.911,
    0.889,
    0.915,
    1.044,
    1.093,
    1.092,
    1.078,
    1.085,
    1.046,
    0.965,
    0.795,
    0.745,
)
EXPECTED_HINDSIGHT_RATIO = 2.03
EXPECTED_HINDSIGHT_PROFIT = 1.03
EXPECTED_SHARE_MAX_GE_2 = 0.25
EXPECTED_WEDNESDAY_PROFIT = 0.09
EXPECTED_WEDNESDAY_LOSS_SHARE = 0.53
EXPECTED_BEST_THETA = 2.0
EXPECTED_BEST_THRESHOLD_PROFIT = 0.55
EXPECTED_BEST_THRESHOLD_LOSS_SHARE = 0.54

# Spec section 2.5.
EXPECTED_STATIONARY: tuple[float, ...] = (0.3463, 0.2474, 0.1476, 0.2588)
STATIONARY_TOL = 0.006
MAX_PRICE_CEILING = 660

WEDNESDAY_SLOT = 4
"""0 = Monday AM, so slot 4 is Wednesday AM (mean ratio 1.093 in the reference)."""


def simulate(n_weeks: int, seed: int) -> dict[str, np.ndarray]:
    """Draw ``n_weeks`` weeks and return them as arrays."""
    generator = PriceGenerator(seed=seed)
    weeks = generator.weeks(n_weeks)
    return {
        "patterns": np.array([w.pattern for w in weeks], dtype=np.int64),
        "bases": np.array([w.base for w in weeks], dtype=np.int64),
        "prices": np.stack([w.prices for w in weeks]).astype(np.int64),
    }


def threshold_profit_ratios(ratios: np.ndarray, theta: float) -> np.ndarray:
    """Profit per turnip (in base units) of "sell at the first slot >= theta, else Sat PM"."""
    reached = ratios >= theta
    any_reached = reached.any(axis=1)
    first = np.argmax(reached, axis=1)
    sell_ratio = np.where(any_reached, ratios[np.arange(len(ratios)), first], ratios[:, -1])
    return sell_ratio - 1.0


def check_best_theta(checker: Checker, theta: float) -> None:
    """Print the best-theta row and count a miss as a Gate 1 failure.

    The accepted gap is 0.1, the tolerance this row has always used. A miss
    increments ``checker.failures``, so the process exit code follows the
    printed FAIL.
    """
    ok = abs(float(theta) - EXPECTED_BEST_THETA) <= 0.1
    if not ok:
        checker.failures += 1
    print(
        f"{'best threshold (grid 1.0..3.0)':<38}{EXPECTED_BEST_THETA:>10.4f}"
        f"{float(theta):>10.4f}{'':>6}{'ok' if ok else 'FAIL':>6}"
    )


def sweep_best_threshold(
    ratios: np.ndarray,
    thetas: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(best theta, mean profit ratio, losing share)`` over the grid."""
    best = (-np.inf, 0.0, 0.0)
    for theta in thetas:
        profit = threshold_profit_ratios(ratios, float(theta))
        value = float(profit.mean())
        if value > best[0]:
            best = (value, float(theta), float((profit < 0).mean()))
    return best[1], best[0], best[2]


class Checker:
    """Tiny table printer with pass/fail bookkeeping."""

    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, expected: float, actual: float, tol: float) -> None:
        ok = abs(actual - expected) <= tol
        if not ok:
            self.failures += 1
        print(
            f"{name:<38}{expected:>10.4f}{actual:>10.4f}{'':>6}"
            f"{'ok' if ok else 'FAIL':>6}   (tol {tol:g})"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run all Gate-1 checks; return 0 if they pass."""
    parser = argparse.ArgumentParser(description="Reproduce the spec's reference values.")
    parser.add_argument("--n-weeks", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=12_345)
    parser.add_argument("--tol", type=float, default=0.02)
    parser.add_argument("--env-episodes", type=int, default=2_000)
    args = parser.parse_args(argv)

    print(f"generating {args.n_weeks} weeks (seed {args.seed}) ...\n")
    data = simulate(args.n_weeks, args.seed)
    ratios = data["prices"] / data["bases"][:, None]

    checker = Checker()
    print(f"{'check':<38}{'expected':>10}{'actual':>10}{'':>6}{'status':>6}")
    print("-" * 74)

    # 1. Per-slot mean ratios.
    mean_ratios = ratios.mean(axis=0)
    for slot, (expected, actual) in enumerate(zip(EXPECTED_SLOT_RATIOS, mean_ratios, strict=True)):
        checker.check(f"mean ratio slot {slot:02d}", expected, float(actual), args.tol)

    # 2. Hindsight bound and spike frequency.
    max_ratio = ratios.max(axis=1)
    checker.check(
        "hindsight mean max ratio", EXPECTED_HINDSIGHT_RATIO, float(max_ratio.mean()), args.tol
    )
    checker.check(
        "hindsight profit per turnip",
        EXPECTED_HINDSIGHT_PROFIT,
        float((max_ratio - 1.0).mean()),
        args.tol,
    )
    checker.check(
        "share of weeks max >= 2*base",
        EXPECTED_SHARE_MAX_GE_2,
        float((max_ratio >= 2.0).mean()),
        args.tol,
    )

    # 3. Fixed Wednesday sale.
    wed = ratios[:, WEDNESDAY_SLOT] - 1.0
    checker.check(
        "Wednesday profit per turnip", EXPECTED_WEDNESDAY_PROFIT, float(wed.mean()), args.tol
    )
    checker.check(
        "Wednesday losing weeks", EXPECTED_WEDNESDAY_LOSS_SHARE, float((wed < 0).mean()), args.tol
    )

    # 4. Best threshold rule.
    thetas = np.round(np.arange(1.0, 3.0 + 1e-9, 0.05), 4)
    theta, profit, loss = sweep_best_threshold(ratios, thetas)
    check_best_theta(checker, theta)
    checker.check(
        "best threshold profit per turnip", EXPECTED_BEST_THRESHOLD_PROFIT, profit, args.tol
    )
    checker.check("best threshold losing weeks", EXPECTED_BEST_THRESHOLD_LOSS_SHARE, loss, args.tol)

    # 5. Pattern frequencies and matrix.
    counts = np.bincount(data["patterns"], minlength=4) / len(data["patterns"])
    for pattern, (expected, actual) in enumerate(zip(EXPECTED_STATIONARY, counts, strict=True)):
        checker.check(f"pattern {pattern} share", expected, float(actual), STATIONARY_TOL)
    row_sums = PATTERN_TRANSITION.sum(axis=1)
    if not np.allclose(row_sums, 1.0):
        checker.failures += 1
        print(
            f"{'transition rows sum to 1':<38}{1.0:>10.4f}{row_sums.max():>10.4f}{'':>6}{'FAIL':>6}"
        )
    else:
        print(
            f"{'transition rows sum to 1':<38}{1.0:>10.4f}{row_sums.max():>10.4f}{'':>6}{'ok':>6}"
        )
    stationary = stationary_distribution()
    checker.check(
        "stationary dist matches P",
        0.0,
        float(np.abs(stationary - np.array(EXPECTED_STATIONARY)).max()),
        1e-3,
    )

    # 6. Simulator invariants.
    if data["prices"].max() > MAX_PRICE_CEILING:
        checker.failures += 1
        print(
            f"{'max price <= 660':<38}{660:>10.0f}{data['prices'].max():>10.0f}{'':>6}{'FAIL':>6}"
        )
    else:
        print(f"{'max price <= 660':<38}{660:>10.0f}{data['prices'].max():>10.0f}{'':>6}{'ok':>6}")
    pattern2 = ratios[data["patterns"] == 2]
    monotone = bool((np.diff(pattern2, axis=1) <= 1e-12).all()) if len(pattern2) else True
    if not monotone:
        checker.failures += 1
    print(
        f"{'pattern 2 never increases':<38}{1:>10.0f}{float(monotone):>10.0f}{'':>6}"
        f"{'ok' if monotone else 'FAIL':>6}"
    )

    # 7. Environment reproduces the analytic values on the same weeks.
    print("\nenvironment vs analytic values on a fixed evaluation set:")
    eval_set = build_eval_set(
        n_episodes=args.env_episodes, n_weeks=1, seed=args.seed, name="refcheck"
    )
    env = TurnipEnv(level="L1")
    analytic_ratios = eval_set.prices[:, 0, :] / eval_set.bases[:, 0, None]

    cases = {
        "fixed_slot_04": (FixedSlotPolicy(4), analytic_ratios[:, WEDNESDAY_SLOT] - 1.0),
        "threshold_2.00": (ThresholdPolicy(2.0), threshold_profit_ratios(analytic_ratios, 2.0)),
        "hindsight": (HindsightPolicy(), analytic_ratios.max(axis=1) - 1.0),
    }
    for name, (policy, expected_profit) in cases.items():
        frame = add_derived_columns(run_policy(env, lambda p=policy: p, eval_set, policy_name=name))
        actual = float(frame["profit_ratio"].mean())
        expected = float(np.mean(expected_profit))
        checker.check(f"env {name}", expected, actual, 1e-6)

    print("-" * 74)
    if checker.failures:
        print(f"RESULT: {checker.failures} check(s) FAILED")
        return 1
    print("RESULT: all checks passed (Gate 1)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
