# Turnip Market RL — Simulator and Baselines (Phase 1)

An RL environment for the *Animal Crossing: New Horizons* turnip market, built for the
final project of *Introduction to Reinforcement Learning* (Prof. Teddy Lazebnik).

**Status.** Phase 1 is complete: the simulator, the observation builders, the fixed
evaluation sets, the metrics and the four simple baselines. The learning agents (DQN,
PPO, PPO with memory) and the Bayesian filter are **not** implemented yet — this repo
is the substrate they plug into. Everything they need is listed in
[Interfaces for Phase 2](#interfaces-for-phase-2).

The problem in one sentence: Daisy Mae sells turnips every Sunday at a random price; between
Monday and Saturday the selling price changes twice a day according to one of four hidden
patterns; unsold turnips spoil at the end of the week. The agent decides **how many turnips to
buy** and **when to sell them** to maximise profit, without knowing the pattern.

---

## 1. Quick start

The simulator needs Python ≥ 3.10. If your machine only has the system Python, install
[`uv`](https://docs.astral.sh/uv/) first (it is user-local, no `sudo`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
```

Then:

```bash
make install            # uv venv --python 3.12 .venv && pip install -e ".[dev]"
make test               # pytest (117 tests, ~15 s)
make reference          # Gate 1: reproduce the spec's reference values (~6 s)
make baselines LEVEL=L1 SPLIT=validation      # baseline table, ~1 min
make sweep    LEVEL=L1 SPLIT=validation       # + threshold grid search
make eval-sets          # write results/eval/*.npz for the agents
```

Equivalent raw commands (no `make`):

```bash
.venv/bin/python -m pytest
.venv/bin/python -m turnip.reference_check
.venv/bin/python -m turnip.baselines.compare --level L1 --split validation
.venv/bin/python -m turnip.eval_sets --split test --level L2 --n-weeks 12 --n-episodes 2000
```

---

## 2. Repository layout

```
turnips-simulator/
├── configs/env.yaml           # every parameter, single source of truth
├── turnip/
│   ├── price_generator.py     # gen_week(), Week, PriceGenerator, transition matrix
│   ├── env.py                 # TurnipEnv (gymnasium), levels L0/L1/L2
│   ├── obs.py                 # observation layouts: min | hist | belief | pattern_known
│   ├── eval_sets.py           # fixed, cached evaluation sets (.npz) + CLI
│   ├── metrics.py             # profit/ROI/CVaR, bootstrap CIs, paired comparison
│   ├── rollout.py             # run_policy / run_policies over an evaluation set
│   ├── policy.py              # the Policy protocol shared by baselines and agents
│   ├── config.py              # YAML loading, EnvConfig, run-config saving
│   ├── reference_check.py     # Gate 1 acceptance script
│   └── baselines/             # random, fixed_slot, threshold, hindsight, compare CLI
├── tests/                     # pytest suite (simulator tests in spec section 2.5)
├── results/                   # summaries in git; heavy rows/.npz are gitignored
└── Documents/                 # the implementation spec (this file describes the code)
```

---

## 3. The simulator

### 3.1 What is modelled

| Fact | Value used |
|---|---|
| Sunday price (Daisy Mae), also the base of the week's sell prices | uniform integer `90..110` |
| Selling slots | 12: Monday AM … Saturday PM (`slot 0..11`) |
| Price of a slot | `int(float32(multiplier * base) + float32(0.99999))` |
| Hidden patterns | 0 fluctuating, 1 large spike, 2 constantly decreasing, 3 small spike |
| Pattern transition | `PATTERN_TRANSITION` (rows = previous, columns = next) |
| First week's previous pattern | drawn from the stationary distribution `[0.3463, 0.2474, 0.1476, 0.2588]` |
| Unsold turnips | spoil at the end of the week (after Saturday PM) |

The generator is a faithful re-implementation of the reverse-engineered game code
(Ninji / Treeki's `TurnipPrices::calculate()`, cross-checked with mcpower's documentation).
It is a **modelling assumption**, not a claim about every retail copy of the game — state
this in the report.

### 3.2 Verification (Gate 1)

`make reference` runs `turnip/reference_check.py`, which reproduces the spec's reference
table over 200,000 simulated weeks:

| Check | Reference | Measured |
|---|---|---|
| Mean price/base per slot (Mon AM … Sat PM) | 0.911 … 0.745 | matches within ±0.02 |
| Hindsight (sell at the week's max) | mean ratio 2.03 → +103% per turnip | 2.03 |
| Weeks with max price ≥ 2 × base | 25% | 25% |
| Fixed Wednesday sale | +9% per turnip, 53% losing weeks | +9%, 53% |
| Best threshold rule (θ ≈ 2.0) | +55% per turnip, 54% losing | +55%, 54% |
| Pattern shares | 34.63 / 24.74 / 14.76 / 25.88 % | within ±0.6 pp |
| Max price over 200k weeks | ≤ 660 | 660 |
| Pattern 2 never increases | always | always |
| Same seed → same series | required | required |

It also checks that the environment, the policies and the metrics reproduce the analytic
values computed directly from the price arrays (to `1e-6`), which is what ties the
simulator to the MDP.

---

## 4. The MDP

### 4.1 Episode and decision points

| Level | Episode | Steps |
|---|---|---|
| `L0` | one week, hidden pattern **revealed** (sanity only) | 13 |
| `L1` | one week, hidden pattern | 13 |
| `L2` | `n_weeks` consecutive weeks (4 or 12), wealth carries over | 13 · N |

Step 0 of every week is Sunday (buy); steps 1..12 are the selling slots.

### 4.2 Actions — `Discrete(5)`

The action index `a ∈ {0..4}` is the numerator of the fraction `a/4 ∈ {0, ¼, ½, ¾, 1}`:

* **Sunday:** buy `floor(a/4 · bells / base)` turnips, `base` bells each.
* **Selling slot:** sell `floor(a/4 · held)` turnips at the slot price (`a = 4` = sell all).

Every action is always legal (selling nothing does nothing), so there is **no action
masking**. Integer arithmetic is used to avoid floating-point edge cases.

### 4.3 Reward

* `risk_mode=neutral` (default): `r = Δbells / B0`, `γ = 1`, so the episode return is the
  profit in units of the initial budget `B0 = 100_000`. Buying is negative, selling positive.
* `risk_mode=log`: reward is `0` everywhere except the last slot of each week, where
  `r = log(W_end / W_start_of_week)`. This makes the purchase-size action non-trivial
  (a log-utility investor punishes variance), which is what the `L2` extension is for.

Return identity checked by tests: `Σ r · B0 = final_wealth − B0 − income_total`.

### 4.4 Budget and weekly income (`L2`)

* Start: `B0 = 100_000` bells (≈ 1,000 turnips).
* A weekly income (`weekly_income`, default 5% of `B0`) is added at the start of weeks
  2..N, so a catastrophic week is not an absorbing state.
* Not modelled: inventory limits, fees, selling to other players.

### 4.5 Hidden state

The pattern, its configuration (phase lengths, spike position, decreasing rate) and all
future prices are hidden. The agent sees only what `obs_mode` allows.

---

## 5. Observation modes

All observations are flat `float32` vectors clipped to declared bounds.

| `obs_mode` | L1 size | Content | Intended user |
|---|---|---|---|
| `min` | 17 | 13-way phase one-hot, current price/base, base/100, `held·base/B0`, `bells/B0` | PPO **with and without** memory |
| `hist` | 41 | `min` + 12 price ratios of the slots seen + 12-way mask | DQN (frame-stacking analogue) |
| `belief` | 22 | `min` + `P(pattern | prices)` + `E[future max ratio]` | ablation / plan B |
| `pattern_known` | 21 | `min` + one-hot of the true pattern | `L0` sanity only |

On `L2`, `min`/`hist`/`belief` gain a `week_fraction` feature, and `hist` also gains the
previous week's full ratio vector (+12), giving 18 / 54 / 23.

Why `min` for **both** PPO variants: the difference between them must be the memory, not
the input (spec section 5.5). `turnip.obs.obs_layout()` returns name → slice, so notebooks
and the report can refer to features by name.

---

## 6. Evaluation protocol

* **Disjoint seeds**: train `1000+`, validation `2000·100+w`, test `9001·100+w`
  (`w` = weeks per episode), so a 4-week test set is not a prefix of the 12-week one.
* **Common random numbers**: every agent replays the *same* weeks through
  `env.reset(options={"weeks": [...]})`, so comparisons are paired per week.
* **Fixed sets**: `L1` 10,000 weeks; `L2` 2,000 episodes of 4 and 12 weeks.

Metrics (`turnip.metrics`):

| Metric | Definition |
|---|---|
| `profit` | weekly profit in bells: `revenue − spent` (spoiled turnips remain a cost) |
| `profit_ratio` | `profit / (bought · base)` — profit per turnip in units of the base price (the spec's "+55% per turnip") |
| `roi` | `profit / spent` |
| `losing_share` | share of weeks with `profit < 0` |
| `cvar5` | mean of the worst 5% of weekly profits |
| `mean_max_ratio` | mean hindsight ceiling of the evaluated weeks |

Uncertainty: percentile bootstrap CIs (`bootstrap_ci`) and **paired** per-week differences
against a reference agent (`paired_difference`), which is far more sensitive than comparing
two means on this high-variance market.

---

## 7. Baselines (already implemented)

| Policy | What it does | Purpose |
|---|---|---|
| `RandomPolicy` | uniform random action | floor |
| `FixedSlotPolicy(j)` | buy 100% Sunday, sell 100% at slot `j` (sweep `j = 0..11`) | "no timing thought" |
| `ThresholdPolicy(θ)` | buy 100% Sunday, sell all at the first slot with `price/base ≥ θ`, else Saturday PM; optional two-threshold variant | required simple baseline |
| `HindsightPolicy` | sell at the week's maximum price (reads `info["privileged"]`) | unreachable ceiling |

Measured on the validation split (10,000 weeks, `make baselines LEVEL=L1`):

| Policy | profit/week (bells) | profit ratio | losing weeks |
|---|---|---|---|
| random | −7,908 | −0.079 | 69% |
| best fixed slot (04/05) | +9,311 | +0.093 | 55% |
| threshold θ = 2.00 | +55,871 | **+0.559** | 53% |
| hindsight | +102,769 | +1.028 | 15% |

The expected ordering `random < best fixed slot < threshold ≤ Bayesian < hindsight` holds,
which is the pipeline sanity check of spec section 4.4.

> **Design consequence** (spec 2.6): even a dumb threshold rule earns ≈ 0.56 and hindsight is
> ≈ 1.03, so the interesting range where the advanced agents compete is narrow. Conclusions
> require ≥ 10k weeks and paired CIs — not small differences between means.

---

## 8. Interfaces for Phase 2

Nothing in this repo needs to change to add an algorithm. Three seams:

**1. A policy.** Implement `turnip.policy.Policy`:

```python
class SB3Policy:
    name = "ppo"

    def __init__(self, model):
        self.model = model

    def reset(self, info): ...
    def act(self, obs, info) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)
```

**2. A belief provider** (for `obs_mode="belief"` and for the Bayesian baseline). Pass a
callable to the environment; it receives an `ObsContext` that has **no privileged fields**,
so the filter cannot leak the true pattern:

```python
env = TurnipEnv(level="L1", obs_mode="belief", belief_provider=my_filter)
# my_filter(ctx) -> (np.ndarray shape (4,), expected_future_max_ratio: float)
```

**3. The evaluation harness.** `turnip.rollout.run_policies(env, factories, eval_set)` runs
any set of policies on the same fixed weeks and returns a per-week `DataFrame` ready for
`turnip.metrics`.

Training (SB3) is independent of all this: the environment is a plain `gymnasium.Env` with
`Box` observations and `Discrete(5)` actions, and `check_env` passes for every mode/level.
Note that SB3 agents see only `obs`; `info` (and `info["privileged"]`) is never passed to
them, so the hindsight/practice of cheating is confined to the baselines that declare it.

---

## 9. Configuration

`configs/env.yaml` contains defaults, per-level presets (`L0`, `L1`, `L2_4`, `L2_12`), the
seed ranges, evaluation-set sizes and the threshold grid. `turnip.config` loads and merges
them, and every CLI writes the configuration it used next to its results
(`results/*_config.yaml`).

To change the environment, edit the YAML — not constants in code.

---

## 10. Tests

```bash
.venv/bin/python -m pytest            # 117 tests
.venv/bin/python -m pytest -m "not slow"   # skip the 200k-week statistical tests
```

Coverage of the risky parts: price-distribution acceptance tests (spec 2.5), Gymnasium
`check_env` for all observation modes and levels, accounting identities (reward = profit,
spoilage, weekly income, log reward), observation layout/bounds, no pattern leakage in
`min`, deterministic replay of fixed weeks, evaluation-set structure/persistence, metrics
and paired comparison on synthetic data, baseline behaviour, and the Gate-1 script.

---

## 11. Notes for the report

* Call the model-based competitor the **"Bayesian baseline"**, never "the optimal solution":
  optimality is not proven (spec 5.2).
* State the modelling assumptions (stationary rules, generator as reverse-engineered, no
  first-purchase rule, no inventory limits) — they are listed in `turnip.config.ASSUMPTIONS`.
* Runtime on a laptop, CPU only: `make reference` ≈ 6 s, `make baselines LEVEL=L1` ≈ 1 min,
  full test suite ≈ 15 s.
