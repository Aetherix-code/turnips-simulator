# Turnip Market RL — Implementation Spec for the Final Project

Course: Introduction to Reinforcement Learning (2143704), Prof. Teddy Lazebnik.
Audience: whoever builds the code. This document answers "what to build, in what order, and when is it done", mapped to the professor's requirements.
Code names, parameters and commands are in English as written.

---

## 0. Key Decisions (read first)

| Topic | Decision |
|---|---|
| Problem | An RL agent that manages the Animal Crossing: New Horizons turnip market: how many turnips to buy on Sunday, and when to sell between Monday and Saturday. |
| Environment | Our own simulator, matched to the game's decoded code (section 2). The environment is **stationary**: probabilities are fixed. Do not add rule changes over time (concept drift); it is outside the course scope. |
| Levels | **L0** sanity (the pattern is known to the agent) → **L1** single week, hidden pattern → **L2** several consecutive weeks (N=4, N=12) with a cumulative budget → **L3** optional (information shared between players). |
| Agents | Trivial baselines, threshold rule, Bayesian solution, DQN, PPO without memory, PPO with memory. |
| Knowledge of the rules | The RL agents get **neither** the generation rules **nor** the pattern (except in L0). Only the Bayesian baseline knows the rules. The gap between them is the central finding. |
| Wording in the report | Write "Bayesian baseline", not "optimal solution". Optimality is not proven (section 5.2). |
| Threshold rule | **Yes, build it.** It is cheap, it is required as a simple baseline, and it validates the whole pipeline (environment, evaluation). |
| Libraries | Python ≥3.10, `gymnasium`, `numpy`, `scipy`, `torch` (CPU), `stable-baselines3`, `sb3-contrib` (RecurrentPPO), `optuna`, `pandas`, `matplotlib`, `pyyaml`, `pytest`, `tensorboard`. Pin versions. |
| Hardware | Everything runs on a laptop with no GPU. An episode is 13 steps in the single-week setting. |

---

## 1. Professor's Requirements → Deliverables

Source: `Final_project_guideline.pdf`. Acceptance check = every row is ticked.

| Requirement (from the guideline) | How we satisfy it | Deliverable |
|---|---|---|
| **Problem formulation** (states, actions, rewards, dynamics, objective) — *graded* | Section 3. Copy into the report almost as is | Problem Formulation chapter |
| **Algorithm selection**, justified — *graded* | 5 agents against 2 baselines, with a justification for each (section 5). Main argument: partial information, hence memory | Methodology chapter |
| **Implementation quality** — *graded* | Repo structure, tests, type hints, README (section 4) | Git repo |
| Data & environment: sufficient complexity, environment creation | Simulator validated against decoded code + statistical tests | `turnip/price_generator.py` |
| In-depth hyperparameter tuning | Optuna for every algorithm, on separate seeds (section 6) | Tables + search plots |
| Evaluation metrics and comparison between approaches | Shared evaluation protocol, CIs, paired analysis (section 4.4) | Results chapter |
| Innovation | Multi-week with cumulative budget, an agent that learns without the generation rules, comparison against a Bayesian baseline | Discussion chapter |
| Practical impact | Framed as a pricing / optimal-stopping problem under partial information | Conclusion |
| Code: clean, reproducible, Git | Sections 4 and 7 | Repo + README |
| Report 8–20 pages (excluding references), Arial 12, 1.5 spacing, 1" margins | Section 7 | PDF |
| 15-minute presentation | Section 7 | Slides |

Report structure per the guideline: Overview, Problem Formulation, Methodology, Results, Discussion, Conclusion. Grading: 90% project, 10% in-class presentation.

---

## 2. Environment Specification (verified against sources)

### 2.1 Sources and how they were verified

The simulator is built from Ninji's decompiled game code (C version by Treeki) and checked against the mcpower documentation page. The two tables (transitions and formulas) agree. One more check: the stationary distribution of the transition matrix is 34.63% / 24.74% / 14.76% / 25.88% (patterns 0 to 3), exactly as on the documentation page. The code in section 2.4 was run on 200,000 weeks and passed all the tests in section 2.5.

**Warning:** the details were collected through automatic summaries of the pages. Before freezing the spec, go over the original gist once and verify there is no deviation (especially the `rate` re-draw at the start of each decreasing phase in pattern 0). The game may have changed in an update, and some players report prices that do not match the patterns. State this in the report as a modeling assumption.

### 2.2 Week structure

- Sunday: Daisy Mae sells at `base` ~ uniform integer 90..110 (it also serves as the base for all of the week's sell prices at Nook's Cranny).
- 12 selling slots: Monday AM/PM, Tuesday AM/PM, ..., Saturday AM/PM. Slot index `s = 0..11`.
- Slot price = `intceil(multiplier × base)`, with `intceil(v) = int(float32(v) + float32(0.99999))`.
- Unsold turnips spoil at the end of the week (after Saturday PM).
- Each week's pattern is chosen according to the previous week's pattern (matrix below). The pattern is hidden from the agent.

### 2.3 Transitions between patterns

Rows = previous pattern, columns = next pattern. Pattern numbering: **0** = fluctuating (two dips), **1** = large spike, **2** = constantly decreasing, **3** = small spike.

```
P = [[.20,.30,.15,.35],
     [.50,.05,.20,.25],
     [.25,.45,.05,.25],
     [.45,.25,.15,.15]]
```

Initial previous pattern: sample from the stationary distribution. The in-game rule "first-ever purchase forces pattern 3" is not simulated.

### 2.4 Reference code (tested)

```python
import numpy as np

P = np.array(
    [
        [0.20, 0.30, 0.15, 0.35],
        [0.50, 0.05, 0.20, 0.25],
        [0.25, 0.45, 0.05, 0.25],
        [0.45, 0.25, 0.15, 0.15],
    ]
)


def intceil(v):
    return int(np.float32(v) + np.float32(0.99999))


def randfloat(rng, a, b):  # [a,b) in the direction of b; a>b gives (b,a]
    return a + (b - a) * rng.random()


def gen_week(rng, prev_pattern):
    pattern = int(rng.choice(4, p=P[prev_pattern]))
    base = int(rng.integers(90, 111))
    prices = []

    def dec_run(rate, n, fixed, extra):
        for _ in range(n):
            prices.append(intceil(rate * base))
            rate -= fixed
            rate -= randfloat(rng, 0, extra)

    if pattern == 0:  # high, dec, high, dec, high
        dec1 = 3 if rng.random() < 0.5 else 2
        dec2 = 5 - dec1
        hi1 = int(rng.integers(0, 7))
        hi23 = 7 - hi1
        hi3 = int(rng.integers(0, hi23))
        hi2 = hi23 - hi3
        for kind, n in [("hi", hi1), ("dec", dec1), ("hi", hi2), ("dec", dec2), ("hi", hi3)]:
            if kind == "hi":
                prices += [intceil(randfloat(rng, 0.9, 1.4) * base) for _ in range(n)]
            else:  # rate re-drawn at the start of each dec phase
                dec_run(randfloat(rng, 0.8, 0.6), n, 0.04, 0.06)
    elif pattern == 1:  # dec, spike, low
        k = int(rng.integers(1, 8))  # initial decreasing slots
        dec_run(randfloat(rng, 0.9, 0.85), k, 0.03, 0.02)
        for lo, hi in [(0.9, 1.4), (1.4, 2.0), (2.0, 6.0), (1.4, 2.0), (0.9, 1.4)]:
            prices.append(intceil(randfloat(rng, lo, hi) * base))
        prices += [intceil(randfloat(rng, 0.4, 0.9) * base) for _ in range(12 - len(prices))]
    elif pattern == 2:  # constantly decreasing
        rate = 0.9 - randfloat(rng, 0, 0.05)
        dec_run(rate, 12, 0.03, 0.02)
    else:  # dec, small spike, dec
        k = int(rng.integers(0, 8))
        dec_run(randfloat(rng, 0.9, 0.4), k, 0.03, 0.02)
        prices += [intceil(randfloat(rng, 0.9, 1.4) * base) for _ in range(2)]
        R = randfloat(rng, 1.4, 2.0)
        prices.append(intceil(randfloat(rng, 1.4, R) * base) - 1)
        prices.append(intceil(R * base))
        prices.append(intceil(randfloat(rng, 1.4, R) * base) - 1)
        if len(prices) < 12:
            dec_run(randfloat(rng, 0.9, 0.4), 12 - len(prices), 0.03, 0.02)
    return pattern, base, prices
```

Note: the original generator uses a different RNG. The distributions are identical, the individual draws are not. That is sufficient.

### 2.5 Simulator acceptance tests (pytest)

| Test | Condition |
|---|---|
| Length | Every week = 12 positive integer prices |
| Ceiling | Maximum over 200k weeks ≤ 660 (theoretical: 6.0 × 110) |
| Pattern 2 | Prices never increase during the week |
| Pattern 1 | Maximum price ≥ 2 × base |
| Matrix | Every row sums to 1 |
| Stationarity | Pattern frequencies over 200k weeks ≈ [34.63, 24.74, 14.76, 25.88] within ±0.6 percentage points |
| Gymnasium | `gymnasium.utils.env_checker.check_env` passes |
| Determinism | Same seed = same price series |

### 2.6 Reference values (from the tested implementation, 200k weeks, price/base ratio)

The final implementation should reproduce them to within ~±0.02:

| Metric | Value |
|---|---|
| Mean ratio per slot (Mon AM ... Sat PM) | 0.911, 0.889, 0.915, 1.044, 1.093, 1.092, 1.078, 1.085, 1.046, 0.965, 0.795, 0.745 |
| Hindsight bound (sell at the week's max price) | mean ratio 2.03, i.e. average profit of about 103% per turnip |
| Weeks where max price ≥ 2 × base | about 25% |
| Fixed mid-week sale (Wednesday) | average profit about 9% per turnip, but about 53% of weeks are losing |
| Best threshold rule (sell when ratio ≥ θ, otherwise Saturday PM), θ≈2.0 | average profit about 55% per turnip, about 54% losing weeks |

**Two design conclusions:**
1. Even a simple threshold rule gives about 55%, and hindsight is about 103%. Everything interesting (Bayesian, RL) lives in the narrow gap between 55% and 103%, and hindsight cannot be reached. So differences between advanced agents are expected to be small, which requires evaluation over a large number of weeks with paired analysis (section 4.4).
2. Under reasonable selling, the average profit per turnip is clearly positive, so with a risk-neutral objective "buy everything" is probably optimal in L1. The purchase-size action becomes interesting only with risk or a cumulative budget (L2). In L1 we keep it in the action space as a sanity check: the agent should learn to buy 100%.

---

## 3. Problem Formulation (to copy into the report)

### 3.1 Episode structure

| Level | Episode | Decision points |
|---|---|---|
| L0, L1 | One week | 13: Sunday (buy) and 12 selling slots |
| L2 | N weeks (4, 12) | 13 × N. The budget carries over between weeks, and the next pattern is chosen according to the previous one |

### 3.2 Action space

`Discrete(5)`: fractions `f ∈ {0, 0.25, 0.5, 0.75, 1.0}`. The meaning depends on the phase (the agent sees the phase in its observation):
- **Sunday:** buy `floor(f × bells / base)` turnips.
- **Monday to Saturday:** sell `floor(f × held)` turnips at the slot's price. `f=1` sells everything. `f=0` waits.
- Every action is always legal (selling with no inventory does nothing), so no action masking is needed.
- Turnips left after Saturday PM spoil. The flag `auto_liquidate_last_slot` (default `False`) sells them automatically.

### 3.3 Reward

`r = Δbells / reward_scale`, with `reward_scale = B0` and `γ = 1` (finite episodes). Buying gives a negative reward and each sale a positive one, so the return is the episode's profit. Optional in L2: a risk-sensitive reward, `risk_mode ∈ {neutral, log}` (logarithmic utility on end-of-week wealth).

### 3.4 Budget

- `B0 = 100_000` bells (about 1,000 turnips), a parameter.
- In L2: weekly income `weekly_income` (default 5% of `B0`), so that a loss is not an absorbing state. If wealth < `base`, no purchase is possible that week.
- Not simulated: inventory limits (slots), fees, buying from multiple players.

### 3.5 Hidden state and observations

Hidden state: the pattern, the pattern's parameters (phase lengths, spike position, rate) and future prices. The agent sees only past prices. Observation types (`obs_mode`):

| `obs_mode` | Content | Used by |
|---|---|---|
| `min` (memoryless) | Phase and time (one-hot over 13 points), current price ratio to `base`, `base/100`, inventory fraction, wealth / `B0`, week index (in L2) | PPO without memory, PPO with memory (RecurrentPPO), DQN-min |
| `hist` | `min` + a vector of the 12 previous price ratios (zeros for what has not been seen) + mask; in L2 also the previous week's vector | DQN, PPO+hist |
| `belief` | `min` + Bayesian distribution over the 4 patterns + expected future maximum | Hybrid (ablation) |
| `pattern_known` (L0) | `min` + one-hot of the true pattern | Sanity only |

Choosing `min` for memoryless PPO (rather than `hist`) is deliberate: it is what makes the difference between it and the PPO with memory meaningful. DQN gets `hist` by default (like frame stacking in Atari), with a `min` run as an ablation.

### 3.6 Dynamics and objective

Dynamics: the generator of section 2. Objective: maximize expected average weekly profit (L1) or expected wealth after N weeks (L2).

---

## 4. Phase 1 — Infrastructure

**Mandatory order:** do not build any algorithm before all of section 4 passes its acceptance tests.

### 4.1 Repo layout

```
turnip-rl/
├── README.md                # end-to-end run instructions, every command
├── pyproject.toml           # pinned versions
├── Makefile                 # make test | baselines | train ALGO=... SEED=... | report
├── configs/                 # env.yaml, ppo.yaml, dqn.yaml, ppo_rec.yaml, optuna/*.yaml
├── turnip/
│   ├── price_generator.py   # gen_week + Generator(seed) interface (section 2.4)
│   ├── env.py               # TurnipEnv (gymnasium), levels L0..L2
│   ├── obs.py               # min | hist | belief | pattern_known
│   ├── eval_sets.py         # create and save fixed evaluation sets (.npz)
│   ├── metrics.py           # metrics, CIs, paired analysis
│   ├── baselines/           # random.py, fixed_slot.py, threshold.py, hindsight.py
│   ├── bayes/               # filter.py, policy.py
│   ├── agents/              # dqn.py, ppo.py, ppo_recurrent.py (SB3 wrappers)
│   ├── tune.py              # Optuna
│   ├── train.py, evaluate.py
├── tests/                   # pytest
├── results/                 # small CSVs (in git). Heavy models and plots in .gitignore
└── report/                  # LaTeX/Docx + figures
```

### 4.2 Code requirements

- Pure functions with an explicit `np.random.Generator`. No global RNG.
- Type hints and a short docstring per module. `ruff` or `black`.
- Configuration in YAML, not constants in code. Every run saves its config next to its results.
- Git: feature branches, clear commit messages, a `v1-results` tag on the commit that produced the data in the report.

### 4.3 Environment (`TurnipEnv`)

- Gymnasium, `observation_space=Box`, `action_space=Discrete(5)`.
- Parameters: `level`, `n_weeks`, `B0`, `weekly_income`, `obs_mode`, `risk_mode`, `auto_liquidate_last_slot`, `seed`.
- `info` at episode end: patterns, the week's prices, weekly profit (for evaluation use, not part of the observation).

### 4.4 Shared evaluation protocol (critical for a fair comparison)

| Component | Definition |
|---|---|
| Seed sets | **train**, **validation** (for tuning), **test** (for the report only). Disjoint ranges |
| Fixed test set | `test_weeks.npz` with ≥10,000 weeks (in L2: ≥2,000 episodes). All agents are evaluated **on the same weeks** (common random numbers) |
| Training seeds | ≥5 per algorithm and level. Report mean and 95% bootstrap CI |
| Profit | Weekly profit in bells, `ROI = profit / spend` |
| Metrics | Mean profit, standard deviation, **share of losing weeks**, CVaR of the lowest 5%, ratio to the Bayesian baseline (`profit / bayes_profit`), ratio to the hindsight bound |
| Comparing agents | **Paired** per-week difference against the Bayesian baseline, with a 95% CI (greatly reduces variance) |
| Learning efficiency | Environment steps to reach 95% of final performance, and to reach 95% of the Bayesian baseline. Learning curves |
| Cost | Wall-clock time and number of steps per agent |

**Expected ordering (must hold on the test set, otherwise there is a bug):** random < fixed sale < threshold rule ≤ Bayesian baseline < hindsight.

### 4.5 Gate to Phase 2 (Gate 1)

- All tests in section 2.5 pass.
- The reference values in section 2.6 are reproduced (±0.02).
- `make test` is green. The README explains how to run everything.

---

## 5. Phase 2 — The Agents

Build order: **5.0 → 5.1 → 5.2 → 5.3 → 5.4 → 5.5**. Every agent first passes L0 (sanity), then L1, and only then L2.

### 5.0 Trivial baselines

| Baseline | What it does | Purpose |
|---|---|---|
| Random | Random action | Lower bound |
| Full buy + fixed-hour sale | Sell everything at slot j (sweep j=0..11) | Shows what "not thinking" is worth |
| Hindsight | Sell at the week's maximum price | Unreachable upper bound |

### 5.1 Simple threshold rule (required)

- Buy 100% on Sunday. Sell everything when the ratio `price/base ≥ θ`, otherwise at Saturday PM.
- `θ` is chosen by grid search (1.0 to 3.0 in steps of 0.05) on the validation set.
- Optional variant: two thresholds (sell half at θ1, the rest at θ2).
- Reference value (section 2.6): θ≈2.0 gives about 55% per turnip.

### 5.2 Classical Bayesian solution

**Goal:** a model-based baseline that knows the generation rules. **There is no guarantee that it is optimal** (the continuous hidden state prevents an exact DP solution), so we call it the "Bayesian baseline". Do not write "optimal" in the report.

**A. Bayesian filter (`bayes/filter.py`)** — computes `P(pattern, configuration | observed prices)`:
- **72 discrete configurations:** pattern 0: 56 (dec1 ∈ {2,3}, hi1 ∈ 0..6, hi3 ∈ 0..(6−hi1)), pattern 1: 7 (k=1..7), pattern 2: 1, pattern 3: 8 (k=0..7).
- **Prior:** over patterns — the row of matrix P according to the previous pattern (or the belief from the previous week). Over configurations — the uniform draws as in the code.
- **Nearly deterministic observation:** a price `p` means the multiplier `m` is in the interval `[(p−0.99999)/base, (p+0.00001)/base)`. At the spike positions (`-1` in pattern 3), shift the interval by 1.
- **Spike phases (uniform):** the likelihood = overlap of the interval with the support divided by the support width.
- **Decreasing phases:** maintain a density over `rate` on a grid (resolution ~0.0005). In every slot: convolve with the decrement (`−0.04−U(0,.06)` in pattern 0, `−0.03−U(0,.02)` elsewhere), multiply by the interval mask, accumulate the probability (evidence), normalize.
- **Pattern 3, the three peak slots:** depend on `R ~ U(1.4,2.0)`. Integrate over `R` on a grid. Unobserved slots are marginalized.
- **Output:** a distribution over the 4 patterns, and a function `sample_futures(prefix, M)` that samples M continuations of the week from the posterior.

**B. Filter validation (mandatory):**
1. **Calibration:** on 20k simulated weeks, for every prefix length, the predicted probability of the true pattern matches the true frequency (calibration curve).
2. **Comparison to ABC:** a rejection-sampling posterior estimate on coarse simulations converges to the same result within sampling error.
3. At the end of a full week the posterior over the pattern is very sharp (unit test).

**C. Policy (`bayes/policy.py`):**

| Level | Policy | Status |
|---|---|---|
| **B1** (required) | In every slot: sell everything if `price_now ≥ κ · E_post[future max]`. `κ` is tuned on validation (range 0.7–1.0). `E[max]` is computed from `sample_futures` | Required |
| **B2** (stretch) | Longstaff–Schwartz-style approximate DP: simulate whole weeks, and backwards fit a regression of the continuation value on belief features (posterior, phase, current ratio, `E[max]`). Sell if the price ≥ the continuation estimate | If time allows |

**D. Buying and L2:** in L1 buy 100% (see section 2.6). In L2, pass the end-of-week posterior through matrix P as the prior for the next week. For purchase size: simulate the profit of policy B1 and choose the fraction that maximizes the expectation (or `E[log]` with `risk_mode=log`).

**E. Terminology note for the report:** in the proposal to the professor we wrote "Bayesian inference with dynamic programming". If B2 is not built, phrase it in the report as "Bayesian inference with a heuristic policy (B1)", and do not claim DP.

### 5.3 DQN

- **Observation:** `hist` (main), `min` as an ablation.
- **Implementation:** SB3 `DQN` (or a custom Double DQN, if you want to show depth). Must include: replay buffer, target network, ε-greedy with decay, Double DQN (if supported, otherwise a custom implementation).
- **Network:** MLP, `[128,128]` or `[256,256]`, ReLU.
- **γ:** 0.99 or 1.0 (tuned). The episode is finite, so 1.0 is legitimate.
- **Hyperparameter search (Optuna):**

| Parameter | Range |
|---|---|
| learning_rate | 1e-5 to 1e-3 (log) |
| gamma | {0.99, 1.0} |
| buffer_size | 1e4 to 1e6 |
| batch_size | {64,128,256} |
| target_update_interval | 250 to 10,000 |
| exploration_fraction | 0.1 to 0.5 |
| exploration_final_eps | 0.01 to 0.1 |
| train_freq | {1,4} |
| net_arch | [64,64], [128,128], [256,256] |

- **Acceptance:** in L0 close to the Bayesian baseline with a known pattern. In L1 it beats the threshold rule (statistically), or there is an explanation for the failure.

### 5.4 PPO without memory

- **Observation:** `min` only. The agent sees the current price and the time, with no history.
- **Implementation:** SB3 `PPO`, `MlpPolicy`, `VecEnv` with 16–64 parallel environments (episodes are short).
- **Search:**

| Parameter | Range |
|---|---|
| learning_rate | 1e-5 to 1e-3 (log) |
| n_steps | {64,128,256,512} |
| batch_size | {64,128,256,512} |
| n_epochs | 3 to 20 |
| gamma | {0.99, 1.0} |
| gae_lambda | 0.9 to 1.0 |
| clip_range | 0.1 to 0.3 |
| ent_coef | 1e-8 to 1e-1 (log) |
| vf_coef | 0.3 to 1.0 |
| net_arch | [64,64], [128,128] |

- **Role:** shows how much can be achieved without memory. Expected to be weaker than the version with memory, since the current price ratio alone does not identify the pattern.

### 5.5 PPO with memory

- **Observation:** `min` (identical to 5.4, so that the memory is the only difference).
- **Implementation:** `sb3_contrib.RecurrentPPO`, `MlpLstmPolicy`. One LSTM layer.
- **Common mistakes:** resetting the LSTM state at the start of an episode (`episode_start`), passing `lstm_states` during evaluation, `n_steps` that covers at least one whole episode (13, or 13·N in L2).
- **Search:** as in 5.4, plus `lstm_hidden_size` ∈ {32,64,128}, `n_lstm_layers` ∈ {1,2}, `enable_critic_lstm`.
- **Acceptance:** in L1 it should beat memoryless PPO in a paired analysis. If not — check the setup before drawing conclusions.
- **In L2:** the memory crosses week boundaries, so it can learn the pattern's dependence on the previous pattern.

### 5.6 Ablations (small, after the five agents work)

| Ablation | Question |
|---|---|
| PPO + `hist` (no LSTM) | Is memory engineered into the observation worth as much as an LSTM? |
| PPO/DQN + `belief` | How much do we gain by giving the agent the Bayesian posterior? Plan B if unsupervised training does not approach the baseline |
| DQN `min` vs `hist` | How much is history worth to DQN? |
| L0 (known pattern) | Sanity check: RL converges to the baseline with full knowledge |

---

## 6. Experiment and Tuning Plan

### 6.1 Agents × levels matrix

| Agent | L0 | L1 | L2 (N=4) | L2 (N=12) |
|---|---|---|---|---|
| Random, fixed sale, hindsight | ✓ | ✓ | ✓ | ✓ |
| Threshold rule | ✓ | ✓ | ✓ | ✓ |
| Bayesian B1 (and B2 if built) | ✓ | ✓ | ✓ | ✓ |
| DQN | ✓ | ✓ | ✓ | ✓ |
| PPO without memory | ✓ | ✓ | ✓ | ✓ |
| PPO with memory | ✓ | ✓ | ✓ | ✓ |

### 6.2 Tuning

- Optuna (TPE), ~50 trials per algorithm and level, objective = mean profit on the **validation** set, with a limited step budget per trial (measure in a smoke test and document it).
- After tuning: retrain with the best config on ≥5 seeds and run over the **test** set exactly once.
- Save all Optuna studies (table + parameter importance plot) for the report.

### 6.3 Gate 2

Every agent passed L0 (close to the baseline) and L1 with stable training. The CI of the paired difference against the Bayesian baseline is computed. Learning curves are saved.

---

## 7. Report, Code and Presentation

### 7.1 Report

8–20 pages (excluding references), Arial 12, 1.5 spacing, 1" margins. Groups of up to 4 students (larger groups are expected to do a larger project).

| Chapter | Content |
|---|---|
| Project Overview | Motivation, problem summary, what was done |
| Problem Formulation | Section 3 + simulator description (section 2) and modeling assumptions |
| Methodology | The 5 agents and the baselines, the justification for each, Bayesian filter, tuning |
| Results | Comparison table per level, learning curves, CIs, paired analysis, ablations |
| Discussion | Where RL approaches the baseline and where not, the cost of not knowing the rules, limitations (generator assumptions, stationarity, baseline not proven optimal) |
| Conclusion | Findings and contribution |

Must cite the simulator's sources (section 9) and state that the code was rewritten, not copied.

### 7.2 Presentation (15 minutes)

The problem → the formulation → the simulator → the agents → results (one central plot) → what we learned → limitations. A live demo is optional.

---

## 8. Risks and Open Decisions

| Risk / question | Handling |
|---|---|
| The Bayesian baseline is not proven optimal | Call it the "Bayesian baseline". Present it as a comparison point |
| RL does not approach the baseline | Show the `belief` ablation and analyze why (data, architecture, reward). An honest result is a valid result |
| Narrow gap between threshold rule and hindsight (55% vs 103%) | Evaluate on ≥10k weeks with paired analysis. Do not conclude from small differences without CIs |
| Purchase size is trivial in L1 | Stays as a sanity check. The real value is in L2 |
| Generator differs from the current game | State it as a modeling assumption. Verify against the gist before freezing |
| Partial information is outside the course's core material | In the report, present it as building the agent state (lecture 1), and the Bayesian belief as an information state (lecture 2) |
| Concept drift | Outside the course. The environment stays stationary |
| `RecurrentPPO` unstable | Increase `n_steps`, check the LSTM reset, reduce `learning_rate` |
| Time budget | Cut L3 and B2 first. Do not cut L0 and L1 |

---

## 9. Sources

- Ninji, reverse engineering of the turnip price algorithm (cited on the mcpower page).
- Treeki, `TurnipPrices::calculate()` code: https://gist.github.com/Treeki/85be14d297c80c8b3c0a76375743325b
- mcpower, pattern documentation: https://mcpower.github.io/turnips/info
- Prior work (Bayesian estimation and Kelly strategy for the market): https://xn--2-umb.com/20/animal-crossing — cite in the report as background and clarify how our project differs (RL compared against a baseline, without knowledge of the rules).
- Sutton & Barto, Reinforcement Learning: An Introduction.
- Project guidelines and course structure: `Final_project_guideline.pdf`, `Course_structure.pdf`.
