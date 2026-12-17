"""Fixed evaluation sets: a shared, reproducible pool of weeks.

Every agent (baselines now, RL and Bayesian later) is evaluated on **the same
weeks** — common random numbers — which removes most of the noise from the
comparison (spec section 4.4).

An evaluation set is a set of episodes; each episode is a chain of ``n_weeks``
weeks whose patterns follow ``PATTERN_TRANSITION`` (so multi-week episodes are
internally consistent). For ``L1`` an episode is one week and the set is
therefore just a pool of weeks.

Usage (CLI)
-----------
    python -m turnip.eval_sets --split test --level L1 --out results/eval/test_L1.npz
    python -m turnip.eval_sets --split validation --level L2 --n-weeks 4 --n-episodes 2000
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from turnip.price_generator import (
    N_PATTERNS,
    N_SLOTS,
    PATTERN_TRANSITION,
    Week,
    gen_week,
    sample_initial_pattern,
)

#: Disjoint seed ranges per split. Train seeds are for *learning*; the
#: validation split is for tuning, the test split only for the final report.
#: The test seed was 9001 for versions 1 and 2; version 3 uses unseen weeks.
SPLIT_SEEDS: dict[str, int] = {"train": 1_000, "validation": 2_000, "test": 7_301}

DEFAULT_N_EPISODES: dict[str, int] = {"L0": 10_000, "L1": 10_000, "L2": 2_000}


def default_n_weeks(level: str) -> int:
    """Weeks per episode for a level (``L0``/``L1`` are single-week)."""
    return 4 if level == "L2" else 1


@dataclass(frozen=True)
class EvalSet:
    """A frozen pool of episodes with the exact prices that will be replayed."""

    patterns: np.ndarray  # (n_episodes, n_weeks) int64
    bases: np.ndarray  # (n_episodes, n_weeks) int64
    prices: np.ndarray  # (n_episodes, n_weeks, 12) int64
    prev_patterns: np.ndarray  # (n_episodes, n_weeks) int64
    seed: int
    name: str = "eval"

    def __post_init__(self) -> None:
        prices = np.asarray(self.prices, dtype=np.int64)
        patterns = np.asarray(self.patterns, dtype=np.int64)
        bases = np.asarray(self.bases, dtype=np.int64)
        prev = np.asarray(self.prev_patterns, dtype=np.int64)
        if prices.ndim != 3 or prices.shape[2] != N_SLOTS:
            raise ValueError(f"prices must have shape (n_episodes, n_weeks, {N_SLOTS})")
        if patterns.shape != prices.shape[:2] or bases.shape != prices.shape[:2]:
            raise ValueError("patterns/bases must have shape (n_episodes, n_weeks)")
        if prev.shape != prices.shape[:2]:
            raise ValueError("prev_patterns must have shape (n_episodes, n_weeks)")
        if np.any(prices <= 0):
            raise ValueError("every price must be a positive integer")
        object.__setattr__(self, "prices", prices)
        object.__setattr__(self, "patterns", patterns)
        object.__setattr__(self, "bases", bases)
        object.__setattr__(self, "prev_patterns", prev)

    # -- geometry ---------------------------------------------------------- #
    @property
    def n_episodes(self) -> int:
        """Number of episodes in the set."""
        return int(self.prices.shape[0])

    @property
    def n_weeks(self) -> int:
        """Weeks per episode."""
        return int(self.prices.shape[1])

    def __len__(self) -> int:
        return self.n_episodes

    # -- access ------------------------------------------------------------ #
    def episode(self, index: int) -> list[Week]:
        """The ``index``-th episode as a list of :class:`Week` (for ``env.reset``)."""
        return [
            Week(
                pattern=int(self.patterns[index, week]),
                base=int(self.bases[index, week]),
                prices=self.prices[index, week],
            )
            for week in range(self.n_weeks)
        ]

    def episodes(self) -> Iterator[list[Week]]:
        """Iterate over all episodes."""
        for index in range(self.n_episodes):
            yield self.episode(index)

    def flat_weeks(self) -> Iterator[Week]:
        """Iterate over every week of the set, ignoring episode boundaries."""
        for index in range(self.n_episodes):
            yield from self.episode(index)

    def pattern_counts(self) -> np.ndarray:
        """How often each hidden pattern occurs (over all weeks of the set)."""
        counts = np.bincount(self.patterns.reshape(-1), minlength=N_PATTERNS)
        return counts.astype(np.int64)

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str | Path) -> Path:
        """Write the set to a compressed ``.npz`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            patterns=self.patterns,
            bases=self.bases,
            prices=self.prices,
            prev_patterns=self.prev_patterns,
            seed=np.int64(self.seed),
            name=np.array(self.name),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> EvalSet:
        """Read a set written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                patterns=data["patterns"],
                bases=data["bases"],
                prices=data["prices"],
                prev_patterns=data["prev_patterns"],
                seed=int(data["seed"]),
                name=str(data["name"]),
            )

    def describe(self) -> str:
        """One-line human summary (useful in READMEs and logs)."""
        counts = self.pattern_counts()
        share = counts / max(counts.sum(), 1)
        patterns = ", ".join(f"{i}:{s:.1%}" for i, s in enumerate(share))
        return (
            f"{self.name}: {self.n_episodes} episodes x {self.n_weeks} weeks "
            f"(seed {self.seed}); pattern share {patterns}"
        )


def build_eval_set(
    *,
    n_episodes: int,
    n_weeks: int = 1,
    seed: int,
    name: str = "eval",
) -> EvalSet:
    """Generate a fresh evaluation set deterministically from ``seed``."""
    if n_episodes < 1 or n_weeks < 1:
        raise ValueError("n_episodes and n_weeks must be >= 1")

    rng = np.random.default_rng(seed)
    prices = np.zeros((n_episodes, n_weeks, N_SLOTS), dtype=np.int64)
    bases = np.zeros((n_episodes, n_weeks), dtype=np.int64)
    patterns = np.zeros((n_episodes, n_weeks), dtype=np.int64)
    prev_patterns = np.zeros((n_episodes, n_weeks), dtype=np.int64)

    for episode in range(n_episodes):
        prev = sample_initial_pattern(rng)
        for week_index in range(n_weeks):
            week = gen_week(rng, prev)
            prev_patterns[episode, week_index] = prev
            patterns[episode, week_index] = week.pattern
            bases[episode, week_index] = week.base
            prices[episode, week_index] = week.prices
            prev = week.pattern

    return EvalSet(
        patterns=patterns,
        bases=bases,
        prices=prices,
        prev_patterns=prev_patterns,
        seed=int(seed),
        name=name,
    )


def build_split_set(
    split: str,
    *,
    level: str = "L1",
    n_episodes: int | None = None,
    n_weeks: int | None = None,
) -> EvalSet:
    """Build a set for ``split`` in ``{"train", "validation", "test"}``."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"split must be one of {tuple(SPLIT_SEEDS)}, got {split!r}")
    level = level.upper()
    n_weeks = default_n_weeks(level) if n_weeks is None else int(n_weeks)
    if n_episodes is None:
        n_episodes = DEFAULT_N_EPISODES.get(level, 10_000)
    # The seed depends on the level and the horizon, so that a test set for
    # L2 (12 weeks) is not a prefix of the test set for L2 (4 weeks).
    seed = SPLIT_SEEDS[split] * 100 + n_weeks
    return build_eval_set(
        n_episodes=int(n_episodes),
        n_weeks=n_weeks,
        seed=seed,
        name=f"{split}_{level}_{n_weeks}w",
    )


def assert_transitions_consistent(eval_set: EvalSet) -> None:
    """Check that every week's pattern is a legal successor of the previous one.

    Verifies both the chain inside an episode and the stored ``prev_patterns``.
    (The transition matrix is not used to *validate* a draw — any pattern is
    possible with positive probability — so this checks structure only.)
    """
    if eval_set.n_weeks > 1:
        for week in range(1, eval_set.n_weeks):
            if not np.array_equal(eval_set.prev_patterns[:, week], eval_set.patterns[:, week - 1]):
                raise AssertionError("prev_patterns must equal the previous week's pattern")
    if np.any(eval_set.patterns < 0) or np.any(eval_set.patterns >= N_PATTERNS):
        raise AssertionError("pattern ids must be in 0..3")
    if np.any(eval_set.prev_patterns < 0):
        raise AssertionError("prev_patterns must be non-negative")
    if not np.allclose(PATTERN_TRANSITION.sum(axis=1), 1.0):
        raise AssertionError("transition matrix rows must sum to 1")  # pragma: no cover


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m turnip.eval_sets``."""
    parser = argparse.ArgumentParser(description="Build and save a fixed evaluation set.")
    parser.add_argument("--split", default="test", choices=tuple(SPLIT_SEEDS))
    parser.add_argument("--level", default="L1", choices=("L0", "L1", "L2"))
    parser.add_argument("--n-weeks", type=int, default=None, help="weeks per episode")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    n_weeks = args.n_weeks if args.n_weeks is not None else default_n_weeks(args.level)
    eval_set = build_split_set(
        args.split,
        level=args.level,
        n_episodes=args.n_episodes,
        n_weeks=n_weeks,
    )
    assert_transitions_consistent(eval_set)

    out = args.out or Path("results/eval") / f"{eval_set.name}.npz"
    path = eval_set.save(out)
    print(eval_set.describe())
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
