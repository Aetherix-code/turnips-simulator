"""Posterior over the 72 market configurations as selling prices arrive.

Sunday's purchase price is the scale for every later price. It is stored as
``base`` and is never entered as one of the 12 selling observations. Those
observations are Monday morning through Saturday afternoon, slots 0 through 11,
in that order.

Each configuration keeps only the latent state its current phase needs:

- A high, low, or large-spike spike slot is an independent uniform multiplier.
  The five large-spike spike slots use the generator's five bands, in order.
- A decreasing slot uses that pattern's decreasing grid. The first slot of a
  run draws a fresh rate. Later slots in the same run condition the current
  rate and then apply the generator's decrement. The next decreasing run,
  including the run after a small spike, draws a new rate.
- A small-spike peak uses the shared scale for its third, fourth, and fifth
  spike slots (left shoulder, center, right shoulder). The first two spike
  slots are ordinary high prices and do not use that scale.

The configuration weight is multiplied by the marginal likelihood of the new
price and the weights are divided by their sum. The latent, when there is one,
stores the normalized conditional distribution, so the weight is not asked to
carry that likelihood a second time.

If every configuration gives the price probability zero, the weights are set
to the zero vector and left there. The pattern and configuration posteriors
are then zeros. They are not renormalized, and they are not replaced by a
uniform distribution. A later selling price stays at likelihood zero. A new
week cannot propagate that posterior; ``propagated_pattern_prior`` and
``advance_week`` raise. ``reset`` starts an independent episode from an
explicit prior, or from the stationary pattern law when the previous pattern
is unknown.

The filter does not read a hidden pattern id, sample future prices, or choose
a trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from turnip.bayes.configurations import (
    DECREASING,
    HIGH,
    LOW,
    SPIKE,
    MarketConfiguration,
    Phase,
    configuration_prior,
    configurations,
    initial_pattern_prior,
    propagate_pattern_prior,
)
from turnip.bayes.decreasing import (
    DEFAULT_GRID_SPACING,
    DecreasingRateDistribution,
    decreasing_pattern_prior,
    fluctuating_decreasing_prior,
    large_spike_decreasing_prior,
    small_spike_decreasing_prior,
)
from turnip.bayes.likelihood import uniform_price_likelihood
from turnip.bayes.small_spike import SmallSpikePeakDistribution, small_spike_peak_prior
from turnip.price_generator import (
    N_PATTERNS,
    N_SLOTS,
    PATTERN_DECREASING,
    PATTERN_FLUCTUATING,
    PATTERN_LARGE_SPIKE,
    PATTERN_SMALL_SPIKE,
)

# randfloat(0.9, 1.4), including the first two small-spike spike slots.
_HIGH_INTERVAL = (0.9, 1.4)
# randfloat(0.4, 0.9), the large-spike low phase.
_LOW_INTERVAL = (0.4, 0.9)
# The five large-spike spike slots, in generator order.
_LARGE_SPIKE_BANDS = (
    (0.9, 1.4),
    (1.4, 2.0),
    (2.0, 6.0),
    (1.4, 2.0),
    (0.9, 1.4),
)
_DECREASING_PRIOR = {
    PATTERN_FLUCTUATING: fluctuating_decreasing_prior,
    PATTERN_LARGE_SPIKE: large_spike_decreasing_prior,
    PATTERN_DECREASING: decreasing_pattern_prior,
    PATTERN_SMALL_SPIKE: small_spike_decreasing_prior,
}


@dataclass(frozen=True, slots=True)
class _Latent:
    """Conditional state of one configuration inside its current phase."""

    phase_index: int
    decreasing: DecreasingRateDistribution | None = None
    peak: SmallSpikePeakDistribution | None = None


@dataclass(frozen=True, slots=True)
class LatentView:
    """Copied latent grids for one configuration.

    ``decreasing`` is the rate distribution of the next unobserved slot when
    this phase still continues. The filter applies the decrement after the
    observation, so the stored grid is already the next slot. It is the rate
    of the last observed slot only when that slot ended the phase; the next
    slot then belongs to a different phase and this grid is not its rate.
    ``peak`` is the conditional distribution of the shared small-spike scale.
    """

    phase_index: int
    decreasing: DecreasingRateDistribution | None = None
    peak: SmallSpikePeakDistribution | None = None


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _locate(config: MarketConfiguration, slot: int) -> tuple[int, Phase, int]:
    start = 0
    for index, phase in enumerate(config.phases):
        if slot < start + phase.length:
            return index, phase, slot - start
        start += phase.length
    raise RuntimeError(f"slot {slot} is not in the configuration")


class BayesianFilter:
    """Probability weights over all 72 configurations for one week.

    ``pattern_prior`` is the distribution of this week's pattern. Omit it when
    the previous pattern is unknown: the stationary distribution is that
    pattern's law. Pass ``propagated_pattern_prior`` from the previous week,
    or call ``advance_week``, when the previous posterior should be carried
    through the pattern transition. ``reset`` drops that posterior and starts
    an independent episode.
    """

    def __init__(
        self,
        base: int,
        pattern_prior: np.ndarray | None = None,
        *,
        spacing: float = DEFAULT_GRID_SPACING,
    ) -> None:
        spacing = float(spacing)
        if spacing <= 0.0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        self._spacing = spacing
        self._configurations = configurations()
        self._base = 0
        self._weights = np.zeros(len(self._configurations), dtype=np.float64)
        self._latents: list[_Latent | None] = []
        self._next_slot = 0
        self.reset(base, pattern_prior)

    @property
    def base(self) -> int:
        """Sunday's purchase price. It scales selling prices and is not itself one."""
        return self._base

    @property
    def next_slot(self) -> int:
        """Next selling slot, or 12 once every selling slot has been entered."""
        return self._next_slot

    @property
    def spacing(self) -> float:
        """Bin width of the decreasing-rate and small-spike peak grids."""
        return self._spacing

    @property
    def impossible(self) -> bool:
        """True when an observation left the posterior with no probability mass.

        The stored posterior is the zero measure. It is not a uniform distribution.
        """
        return self._next_slot > 0 and float(self._weights.sum()) <= 0.0

    def reset(self, base: int, pattern_prior: np.ndarray | None = None) -> None:
        """Start an independent episode from Sunday's purchase price.

        Latent rates, the small-spike peak scale, and every selling observation
        are discarded. The previous episode's posterior is not propagated.
        """
        base = _as_int(base, "base")
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        belief = initial_pattern_prior() if pattern_prior is None else pattern_prior
        weights = configuration_prior(belief)
        self._base = base
        self._weights = weights
        self._latents = [None] * len(weights)
        self._next_slot = 0

    def observe(self, slot: int, price: int) -> float:
        """Condition on one selling price and return its marginal likelihood.

        ``slot`` 0 is Monday morning and slot 11 is Saturday afternoon. The
        same slot cannot be entered twice. A later slot may repeat the same
        integer. Returns 0 when the price is impossible, or when an earlier
        price already made the week impossible.
        """
        slot = _as_int(slot, "slot")
        price = _as_int(price, "price")
        if not 0 <= slot < N_SLOTS:
            raise ValueError(f"slot must be in 0..{N_SLOTS - 1}, got {slot}")
        if slot < self._next_slot:
            raise ValueError(f"slot {slot} was already observed")
        if slot > self._next_slot:
            raise ValueError(f"expected slot {self._next_slot}, got {slot}")
        if self.impossible:
            self._next_slot = slot + 1
            return 0.0

        likelihoods = np.zeros(len(self._configurations), dtype=np.float64)
        for index, config in enumerate(self._configurations):
            if self._weights[index] <= 0.0:
                continue
            likelihoods[index] = self._likelihood(index, config, slot, price)
        marginal = float(self._weights @ likelihoods)
        self._next_slot = slot + 1
        if marginal <= 0.0:
            self._weights.fill(0.0)
            self._latents = [None] * len(self._configurations)
            return 0.0
        self._weights *= likelihoods
        self._weights /= float(self._weights.sum())
        return marginal

    def configuration_posterior(self) -> np.ndarray:
        """Probabilities of the 72 configurations, in ``configurations()`` order.

        The array sums to one after initialization and after every possible
        observation. It is all zeros after an impossible observation.
        """
        return self._weights.copy()

    def pattern_posterior(self) -> np.ndarray:
        """Probabilities of patterns 0, 1, 2, and 3.

        Zeros when the configuration posterior has no mass. The four entries
        are not replaced by a uniform distribution in that case.
        """
        totals = np.zeros(N_PATTERNS, dtype=np.float64)
        if float(self._weights.sum()) <= 0.0:
            return totals
        for weight, config in zip(self._weights, self._configurations, strict=True):
            totals[config.pattern] += float(weight)
        return totals

    def latent_views(self) -> tuple[LatentView | None, ...]:
        """Copy each configuration's latent grids without changing the filter."""
        views: list[LatentView | None] = []
        for latent in self._latents:
            if latent is None:
                views.append(None)
                continue
            decreasing = None
            if latent.decreasing is not None:
                dist = latent.decreasing
                decreasing = DecreasingRateDistribution(
                    dist.edges.copy(),
                    dist.mass.copy(),
                    dist.fixed,
                    dist.extra,
                    dist.spacing,
                )
            peak = None
            if latent.peak is not None:
                dist = latent.peak
                peak = SmallSpikePeakDistribution(dist.edges.copy(), dist.mass.copy(), dist.spacing)
            views.append(LatentView(latent.phase_index, decreasing, peak))
        return tuple(views)

    def propagated_pattern_prior(self) -> np.ndarray:
        """Push this week's pattern posterior through the pattern transition.

        The result is a prior for the next week's pattern. A zero-mass
        posterior has nothing to propagate, so this raises instead of
        substituting a uniform distribution.
        """
        posterior = self.pattern_posterior()
        if float(posterior.sum()) <= 0.0:
            raise ValueError(
                "the posterior has no probability mass, so it cannot be propagated; "
                "an impossible observation is left at zero rather than replaced "
                "by a uniform prior"
            )
        return propagate_pattern_prior(posterior)

    def advance_week(self, base: int) -> None:
        """Start the next week from the propagated pattern posterior.

        The new ``base`` is that Sunday's purchase price. Decreasing rates and
        the small-spike peak scale are drawn again; they do not carry over.
        """
        self.reset(base, self.propagated_pattern_prior())

    def _likelihood(self, index: int, config: MarketConfiguration, slot: int, price: int) -> float:
        phase_index, phase, offset = _locate(config, slot)
        if phase.kind == HIGH:
            self._latents[index] = None
            return uniform_price_likelihood(price, self._base, *_HIGH_INTERVAL)
        if phase.kind == LOW:
            self._latents[index] = None
            return uniform_price_likelihood(price, self._base, *_LOW_INTERVAL)
        if phase.kind == DECREASING:
            return self._decreasing_likelihood(index, config, phase_index, phase, offset, price)
        if phase.kind == SPIKE and config.pattern == PATTERN_LARGE_SPIKE:
            self._latents[index] = None
            low, high = _LARGE_SPIKE_BANDS[offset]
            return uniform_price_likelihood(price, self._base, low, high)
        if phase.kind == SPIKE and config.pattern == PATTERN_SMALL_SPIKE:
            return self._small_spike_likelihood(index, phase_index, offset, price)
        raise RuntimeError(f"unmapped slot type {phase.kind} on pattern {config.pattern}")

    def _decreasing_likelihood(
        self,
        index: int,
        config: MarketConfiguration,
        phase_index: int,
        phase: Phase,
        offset: int,
        price: int,
    ) -> float:
        latent = self._latents[index]
        if (
            latent is not None
            and latent.phase_index == phase_index
            and latent.decreasing is not None
        ):
            dist = latent.decreasing
        else:
            dist = _DECREASING_PRIOR[config.pattern](spacing=self._spacing)
        likelihood = dist.likelihood(price, self._base)
        if likelihood <= 0.0:
            self._latents[index] = None
            return 0.0
        # The configuration weight absorbs this likelihood. The latent must be
        # the normalized conditional, then the decrement when the run continues.
        updated = dist.condition(price, self._base).normalize()
        if offset + 1 < phase.length:
            updated = updated.propagate()
        self._latents[index] = _Latent(phase_index, decreasing=updated)
        return likelihood

    def _small_spike_likelihood(
        self,
        index: int,
        phase_index: int,
        offset: int,
        price: int,
    ) -> float:
        if offset < 2:
            self._latents[index] = None
            return uniform_price_likelihood(price, self._base, *_HIGH_INTERVAL)
        latent = self._latents[index]
        if latent is not None and latent.phase_index == phase_index and latent.peak is not None:
            peak = latent.peak
        elif offset == 2:
            peak = small_spike_peak_prior(spacing=self._spacing)
        else:
            self._latents[index] = None
            return 0.0
        if offset == 3:
            likelihood = peak.likelihood_peak(price, self._base)
            updated = peak.condition_peak(price, self._base)
        elif offset in (2, 4):
            likelihood = peak.likelihood_shoulder(price, self._base)
            updated = peak.condition_shoulder(price, self._base)
        else:
            raise RuntimeError(f"small-spike phase offset {offset} is outside 0..4")
        if likelihood <= 0.0:
            self._latents[index] = None
            return 0.0
        self._latents[index] = _Latent(phase_index, peak=updated.normalize())
        return likelihood
