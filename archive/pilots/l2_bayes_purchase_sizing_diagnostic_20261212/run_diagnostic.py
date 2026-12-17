"""Runtime check of one-week B1 purchase sizing on three Sunday states.

Uses 16 simulated weeks and 32 inner forecast trajectories. These counts are
provisional. The script does not train, load an RL model, or read the test split.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from turnip.bayes.configurations import initial_pattern_prior
from turnip.bayes.filter import BayesianFilter
from turnip.bayes.purchase import evaluate_sunday_purchases
from turnip.price_generator import PATTERN_NAMES, PATTERN_TRANSITION

OUT = Path(__file__).resolve().parent
N_OUTER = 16
N_INNER = 32
KAPPA = 0.9
SEED = 0


def _state(name: str, bells: int, base: int, prior: np.ndarray) -> dict:
    started = time.perf_counter()
    filt = BayesianFilter(base, prior)
    weights = filt.configuration_posterior().copy()
    decision = evaluate_sunday_purchases(
        filt,
        bells,
        kappa=KAPPA,
        n_outer=N_OUTER,
        n_inner=N_INNER,
        rng=SEED,
    )
    elapsed = time.perf_counter() - started
    if not np.array_equal(filt.configuration_posterior(), weights) or filt.next_slot != 0:
        raise RuntimeError(f"{name} mutated the live filter")
    payload = {
        "name": name,
        "bells": bells,
        "base": base,
        "pattern_names": list(PATTERN_NAMES),
        "pattern_prior": [float(value) for value in prior],
        "evaluations": [
            {
                "action": item.action,
                "quantity": item.quantity,
                "spent": item.spent,
                "expected_profit": item.expected_profit,
            }
            for item in decision.evaluations
        ],
        "selected_action": decision.action,
        "objective": decision.objective,
        "horizon": decision.horizon,
        "seconds": elapsed,
    }
    print(
        f"{name} bells={bells} base={base} action={decision.action} "
        + " ".join(
            f"a{item.action}={item.expected_profit:.1f}" for item in decision.evaluations
        )
        + f" seconds={elapsed:.3f}",
        flush=True,
    )
    return payload


def main() -> None:
    started = time.perf_counter()
    if any((OUT / name).exists() for name in ("states.json", "metadata.json")):
        raise RuntimeError("refusing to overwrite the diagnostic")
    stationary = initial_pattern_prior()
    small_spike = PATTERN_TRANSITION[3].copy()
    decreasing = PATTERN_TRANSITION[2].copy()
    states = [
        _state("first_week_stationary", 100_000, 100, stationary),
        _state("after_small_spike", 250_000, 108, small_spike),
        _state("low_cash_after_decreasing", 5_000, 96, decreasing),
    ]
    (OUT / "states.json").write_text(json.dumps(states, indent=2), encoding="utf-8")
    metadata = {
        "n_outer": N_OUTER,
        "n_inner": N_INNER,
        "kappa": KAPPA,
        "seed": SEED,
        "objective": "expected_trading_profit",
        "horizon": "one_week",
        "risk_penalty": False,
        "total_runtime_seconds": time.perf_counter() - started,
        "versions": {
            "numpy": version("numpy"),
            "gymnasium": version("gymnasium"),
        },
        "rl_models_loaded": False,
        "test_split_accessed": False,
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"total_seconds={metadata['total_runtime_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
