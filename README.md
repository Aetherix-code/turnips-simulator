# Turnip Market RL

A reinforcement-learning project on the *Animal Crossing: New Horizons* turnip market for *Introduction to Reinforcement Learning* (Dr. Teddy Lazebnik).

The agent decides how many turnips to buy on Sunday and when to sell them across twelve selling slots, Monday morning through Saturday afternoon. The week's price pattern is hidden, and unsold turnips spoil after Saturday afternoon. Learned policies are compared with a threshold rule, a Bayesian filter that knows the price rules, and a privileged hindsight policy that sees future prices.

The implementation plan is `Documents/TURNIP_RL_IMPLEMENTATION_SPEC_EN.md`. The current results (version 3) are in `results/final/`. Versions 1 and 2 and earlier pilots are kept under `archive/`. The report and slides in `report/` are built from the version 3 results (`python report/build_figures.py`, `build_report.py`, `build_slides.py`); the PDF exports are not stored, so export them from the DOCX and PPTX.

Reading the saved results does not require training or tuning. The commands below are for reproducing the final run or starting new experiments. The final and ablation model checkpoints are in git under `results/train/`.

## Project summary

The turnip market is a short optimal-stopping problem with a hidden state. A simple price-threshold rule already makes money, and a seller who sees the week's future prices makes more. The project asks how close RL agents get to a Bayesian seller that knows the generator, when the RL agents receive neither the pattern nor the generation rules, and how much memory and belief features are worth.

Two horizons are reported:

- **Week level (L0, L1).** One week. The primary metric is mean weekly trading profit. L0 reveals the hidden pattern and is a sanity level.
- **Multi-week (L2_4, L2_12).** Four or twelve consecutive weeks. Wealth and the pattern transition carry across weeks. The primary metric is mean terminal wealth; trading profit is reported separately as terminal wealth minus the 100,000 starting cash minus external income.

The repository contains the simulator and its validation checks, the reference policies, Double DQN, memoryless PPO and Recurrent PPO, Optuna tuning and its saved studies, Bayesian kappa tuning and calibration/ABC validation, a threshold sweep, multi-seed configuration selection, five-seed final training, full-size held-out test evaluation, paired bootstrap analysis, and L1 observation ablations.

## Simulator and validation

### Market mechanics

Daisy Mae's Sunday price is an integer drawn uniformly from 90 to 110. It is also the base for the week's twelve sell prices at Nook's Cranny. The slot price is `int(float32(multiplier * base) + float32(0.99999))`.

The hidden pattern is one of four: fluctuating (0), large spike (1), constantly decreasing (2), or small spike (3). The next week's pattern depends on the previous week through the transition matrix from the decoded game code; the first week draws its previous pattern from the stationary distribution. The in-game "first purchase forces a small spike" rule is not simulated, and neither are inventory limits, fees, or trades between players. The environment is stationary.

The generator follows the reverse-engineered game procedure: Ninji's reverse engineering, Treeki's `TurnipPrices::calculate()` (<https://gist.github.com/Treeki/85be14d297c80c8b3c0a76375743325b>), and the mcpower pattern notes (<https://mcpower.github.io/turnips/info>). The code was rewritten for this project. This is a modelling assumption about that procedure, not a claim about every retail copy or game update. Background: prior work on Bayesian estimation and a Kelly strategy for the market (<https://xn--2-umb.com/20/animal-crossing>), and Sutton & Barto.

### Simulator acceptance checks

- **Reference check (`turnip/reference_check.py`, Gate 1).** On 200,000 generated weeks (default seed 12345), it checks the per-slot mean price-to-base ratios, the hindsight bound, the share of weeks with a price of at least twice the base, the fixed-Wednesday rule, the best threshold rule, the stationary pattern frequencies, the transition-row sums, the maximum price ceiling, monotonicity of the constantly-decreasing pattern, and that the environment, policies, and metrics reproduce the analytic values on a fixed evaluation set. Ratio checks use tolerance ±0.02 (stationary shares ±0.006; best theta ±0.1; environment consistency 1e-6). Run with `make reference` or `.venv/bin/python -m turnip.reference_check`.
- **Pytest suite (`tests/`).** Covers generator invariants, Gymnasium `check_env`, determinism, L0/L1/L2 environments, observations, evaluation sets, metrics, baselines, the Bayesian filter and policy, Double DQN and PPO wrappers, tuning-sampling rules, and the spec extensions. Run with `make test`.
- **Fixed splits.** Scenario sets are built deterministically from disjoint split bases: train 1000, validation 2000, test 7301 (versions 1 and 2 used 9001). A scenario seed is `split_base * 100 + n_weeks`; for example test seeds are 730101 (L0/L1), 730104 (L2, 4 weeks) and 730112 (L2, 12 weeks), and validation seeds are 200001, 200004 and 200012. Every policy is evaluated on the same fixed episodes (common random numbers).
- **Bayesian filter validation.** Calibration over 20,000 weeks and an ABC comparison, plus a unit test that the posterior is sharp after a full week; see [Bayesian kappa, calibration, and ABC](#bayesian-kappa-calibration-and-abc).

## Levels

Report keys are `L0`, `L1`, `L2_4` and `L2_12`; they are the keys in `configs/env.yaml` and in `turnip.evaluate.LEVELS`. The Gymnasium environment has levels `L0`, `L1` and `L2`; both L2 report keys use `level="L2"` with `n_weeks` 4 or 12, and `L2` is an alias for `L2_4` in the training environment builder.

| Report key | Episode | Decisions | Main observation | Final training | Held-out test size |
| --- | --- | --- | --- | --- | --- |
| `L0` | One week, hidden pattern revealed | 13 | `pattern_known` (all agents) | Curriculum, 100,000 steps | 10,000 weeks (same weeks as L1) |
| `L1` | One week, hidden pattern | 13 | `hist` for DQN; `min` for PPO and Recurrent PPO | Curriculum, 200,000 steps | 10,000 weeks |
| `L2_4` | Four weeks, wealth and pattern transition carry over | 52 | `hist` for DQN; `min` for PPO and Recurrent PPO | Curriculum, 200,000 steps | 2,000 episodes |
| `L2_12` | Twelve weeks, wealth and pattern transition carry over | 156 | `hist` for DQN; `min` for PPO and Recurrent PPO | Curriculum, 200,000 steps | 2,000 episodes |

- Initial wealth is `B0 = 100000` bells. In L2, `B0 // 20 = 5000` bells are paid at the start of weeks 2..N: 15,000 over four weeks and 55,000 over twelve. A policy that never buys ends at 115,000 (L2_4) or 155,000 (L2_12), with trading profit 0.
- `auto_liquidate_last_slot` is false by default; the environment does not auto-liquidate on Saturday afternoon, and unsold turnips spoil at the end of each week.
- L0 is a sanity check: it gives the agents and the L0 Bayesian reference the true pattern, and is not a deployable setting. The reported L0 test uses the same one-week test weeks as L1 because the scenario seed depends only on the horizon.

## Agents and reference policies

### RL agents

- **Double DQN** (`turnip/agents/double_dqn.py`, `dqn.py`). A subclass of Stable-Baselines3 `DQN` whose bootstrap target is `y = r + gamma * Q_target(s', argmax_a Q_online(s', a))`: the online network selects the next action and the target network evaluates it. The replay buffer, target network, epsilon-greedy decay, Huber loss, Adam, and target update interval remain the library implementations. The main observation is `hist`; `min` is an ablation. The selected gamma is 0.99 on L0, L1 and L2_4 and 1.0 on L2_12.
- **Memoryless PPO** (`turnip/agents/ppo.py`). Stable-Baselines3 `PPO` with `MlpPolicy` and the `min` observation.
- **Recurrent PPO** (`turnip/agents/ppo_recurrent.py`). `sb3_contrib.RecurrentPPO` with `MlpLstmPolicy` and the same `min` observation as memoryless PPO. LSTM hidden size, layer count, and the critic-LSTM switch are tuned; the tuned configurations are saved in each `selected_config.json`. The recurrent state is reset at the start of an episode and carried across week boundaries inside an L2 episode. Save/load includes a predict-integrity guard.

Training runs use CPU, one environment, and one torch thread. Evaluation uses deterministic actions (`predict(..., deterministic=True)`), and the recurrent state is reset at the start of each evaluation episode. Each worker replays one episode at a time; the final runner parallelizes across policies and Bayesian chunks with worker processes.

### Reference policies

- **Random.** Uniform action at every decision point, seeded per episode.
- **Fixed slot.** Buys the full budget on Sunday and sells everything at one fixed slot, swept over all 12 slots.
- **Threshold.** Buys the full budget on Sunday; sells everything at the first slot where `price / base >= theta`, otherwise at Saturday afternoon. `theta` is selected on the validation split by a grid search from 1.0 to 3.0 in steps of 0.05 over 10,000 L1 validation weeks, maximizing mean profit ratio. The selected value (2.0) is in `results/threshold_sweep/summary.json`.
- **Bayesian B1 (and A/B).** A filter over the four patterns and 72 discrete configurations (pattern 0: 56, pattern 1: 7, pattern 2: 1, pattern 3: 8), with exact/near-exact price likelihoods, a grid over the decreasing rate, and integration over the small-spike peak scale. It forecasts with 512 predictive trajectories. B1 sells everything when `price >= kappa * E[maximum of strictly later slots]`, sells the remainder on Saturday afternoon, and buys the full budget on Sunday (purchase sizing is disabled). `kappa` is selected per level on validation over 0.70–1.10 in steps of 0.05 (1.0 was selected on every level). On L1 the reference is B1; on L0 it is B1 started from the true pattern (`bayesian_known`), so it has the same information as the L0 agents; on L2, Bayesian A resets to the stationary prior every week and Bayesian B carries the pattern posterior across weeks through the transition matrix. This is a heuristic whose optimality is not proven; it is not a dynamic-programming solution.
- **Hindsight (privileged).** Buys the full budget and sells everything at the maximum future price of the week, which it reads from `info["privileged"]`. It is not deployable and is not a universal optimal upper bound.
- **L0 reference check.** On L0 all three RL agents are compared with `bayesian_known`.

The same Bayesian filter underlies the calibration and ABC studies described below.

## Observations, actions, and reward

Observations are flat `float32` vectors. All `min` variants contain a 13-way phase one-hot (Sunday plus 12 selling slots), the current price ratio, `base / 100`, inventory, and cash. On L2 the inventory and cash terms are `log1p`-scaled for numerical stability and a `week_fraction` feature is added. Except for the intentional `pattern_known` reveal on L0, observations never include `info["privileged"]`; only the hindsight reference reads that field.

| Mode | L1/L0 size | L2 size | Adds | Used by |
| --- | --- | --- | --- | --- |
| `min` | 17 | 18 | Memoryless state; L2 adds week fraction | Memoryless PPO, Recurrent PPO; DQN-`min` ablation |
| `hist` | 41 | 54 | Twelve seen price ratios, a 12-slot mask; L2 adds the previous week's 12 ratios | DQN; PPO-`hist` ablation |
| `belief` | 22 | 23 | Four-pattern posterior and the Bayesian forecast's expected future maximum from `BeliefObservationProvider` | PPO-`belief` and DQN-`belief` ablations |
| `pattern_known` | 21 | — | One-hot of the true pattern | L0 only |

The action space is `Discrete(5)`. Action `a` means the fraction `a/4`:

- Sunday: buy `floor(bells * a / (4 * base))` turnips at `base` each.
- Selling slot: sell `floor(held * a / 4)` turnips at the slot price; action 4 sells the whole inventory.

Every action is legal; selling with an empty inventory does nothing, and action 0 waits or does not buy. No action masking is needed.

The reported training uses `risk_mode=neutral` and a step reward of `delta_bells / B0`; buying gives a negative reward and each sale a positive one. External income is added to cash and is not a reward. For neutral mode the return identity is:

`sum of rewards * B0 = terminal wealth - B0 - income`

A `log` reward mode (weekly log-return on wealth) exists in the environment but was not the final training objective. Gamma was tuned over `{0.99, 1.0}`: the selected DQN configurations use 0.99 on L0, L1 and L2_4 and 1.0 on L2_12; all PPO and Recurrent PPO runs use 1.0.

## Full experiment protocol

`scripts/run_pipeline.sh` runs the whole experiment. All numbers below come from `results/final/tables/`.

- **Final training.** 4 levels × 3 algorithms × 5 training seeds (42–46) = 60 runs from the selected configurations (see [Configuration selection](#configuration-selection)). Every level uses a two-stage curriculum of equal halves (selling-only, then unrestricted): 200,000 steps in total, 100,000 on L0. PPO step counters round up to a whole rollout. Outputs are in `results/train/final/<level>/<algorithm>/seed<seed>/`.
- **Held-out test.** L0 and L1: 10,000 weeks; L2_4 and L2_12: 2,000 episodes. Evaluation is deterministic and every policy replays the same episodes (scenario seeds 730101, 730104, 730112). Before evaluating, the runner writes a manifest with policy specs, model hashes, test sizes and bootstrap settings.
- **References on the test.** Random, hindsight, all 12 fixed-slot policies, the threshold rule, and the Bayesian policy (`bayesian_known` on L0, B1 on L1, A and B on L2).
- **Metrics and inference.** Mean, median, SD, losing-episode share, CVaR 5%, purchase frequency, ROI, ratios to the Bayesian and hindsight references, and paired episode differences with 95% bootstrap intervals (2,000 resamples). Learning efficiency is the first step at which a validation curve reaches 95% of its own final value and of the Bayesian validation value.
- **Checks written by analysis.** `ordering_check.json` (`random < best fixed < threshold <= Bayesian < hindsight` holds on every level) and `gate2_checks.json`.

### Headline results (held-out test)

Each RL cell is the mean over five training seeds of the test mean, with the mean of the five per-seed medians in brackets. L0/L1: mean weekly trading profit. L2: mean terminal wealth. Seed spread is large; see `across_seeds.csv`.

| Policy | L0 | L1 | L2_4 | L2_12 |
| --- | --- | --- | --- | --- |
| Double DQN | 85,846 (35,344) | 86,428 (37,596) | 662,477 (491,814) | 8,601,871 (4,650,870) |
| PPO | 76,810 (35,148) | 61,265 (30,708) | 452,900 (281,846) | 2,401,292 (1,608,192) |
| Recurrent PPO | 91,868 (39,133) | 59,278 (31,771) | 596,675 (392,397) | 9,758,084 (4,631,341) |
| Threshold 2.0 | 52,442 | 52,442 | 352,345 | 3,920,655 |
| Bayesian | 99,180 | 94,573 | 1,158,290 | 141,728,026 |
| Hindsight (privileged) | 100,303 | 100,303 | 1,354,386 | 226,042,775 |

- **L0 sanity check.** Ratios to the known-pattern Bayesian policy: Recurrent PPO 93%, DQN 87%, PPO 77%. PPO misses the 80% target because seed 44 earns only 21,221; its other seeds earn 90,323–91,513.
- **L1.** DQN reaches 91% of the Bayesian policy and beats the threshold rule by 33,987 [32,966, 34,906]. Recurrent PPO does **not** beat memoryless PPO (difference −1,987 [−2,666, −1,338]).
- **L2.** Every seed of every algorithm buys. DQN leads on four weeks and Recurrent PPO on twelve. All agents stay far below the Bayesian policy, especially over twelve weeks. PPO on L2_12 averages below the threshold rule (difference −1,519,363 [−4,057,751, −28,250]).
- **L2 medians.** Wealth compounds without an inventory limit, so means are dominated by rare large episodes (Bayesian B on L2_12: mean 142M, median 37M).
- **Ablations (L1, seeds 42–44, paired differences).** PPO+`hist` − PPO = +14,050 [13,333, 14,786]; DQN `min` − DQN `hist` = −57,742 [−59,236, −56,180]; PPO+`belief` − PPO = +26,744 [25,938, 27,630]; DQN `belief` − DQN `hist` = −21,026 [−22,028, −19,972].

### What changed between versions

- **Version 2** fixed problems found in a review of version 1 (`archive/v1/`): L2 uses the curriculum (in version 1 most L2 PPO seeds never bought); all 12 tuning studies reached 50 trials; the belief feature is now a price ratio; the L0 Bayesian reference receives the known pattern; kappa is searched up to 1.10. Version 2 is in `archive/v2/`.
- **Version 3** adds [configuration selection](#configuration-selection) on three seeds with the full training budget, evaluates on test weeks that no earlier version or pilot used (split 7301), and commits the model checkpoints. The Bayesian filter was also made faster, without changing its outputs.

The changes in version 3 were prompted by the version 2 test results, but selection uses validation only and the test weeks are new.

Each agent as a share of the Bayesian policy, version 2 → version 3. The two versions use different test weeks, so read this as approximate:

| Agent | L0 | L1 | L2_4 | L2_12 |
| --- | --- | --- | --- | --- |
| Double DQN | 86% → 87% | 92% → 91% | 55% → 57% | 3.9% → 6.1% |
| PPO | 72% → 77% | 65% → 65% | 36% → 39% | 2.0% → 1.7% |
| Recurrent PPO | 93% → 93% | 47% → 63% | 51% → 52% | 8.0% → 6.9% |

The clearest gain is Recurrent PPO on L1, where all five seeds now buy. Selection did not help everywhere.

### Course-inspired additions

Two methods from the course were added after the main run (`scripts/extras.py`, results in `results/extras/`). They are scored on the same test weeks as everything else, and the settings they need (ridge strength, number of DAgger rounds) were fixed in advance or chosen on validation episodes. They do not change the main tables.

- **Fitted backward induction** (`turnip/fitted_dp.py`; dynamic programming and function approximation lectures). The Bayesian rule sells when `price >= kappa * E[later maximum]`. This keeps the same filter but replaces that test with a continuation value fitted by ridge regression, working backwards from Saturday to Monday on 6,000 simulated training weeks (500 twelve-week episodes on L2_12). It is an approximate DP, not a proof of optimality.
- **Behaviour cloning and DAgger** (`turnip/imitation.py`; learning-from-people lectures). A 128×128 network on the same `hist` observation as Double DQN is trained to copy the Bayesian policy. Behaviour cloning trains on the expert's own trajectories. DAgger lets the student drive, asks the expert what it would have done in each visited state, and trains on all answers (four rounds). The expert reads public prices only.

Mean test result, with the paired difference to the Bayesian policy and a 95% bootstrap interval:

| Policy | L1 | L2_4 | L2_12 |
| --- | --- | --- | --- |
| Bayesian | 94,573 | 1,158,290 | 141,728,026 |
| Fitted backward induction | 94,669 (+96 [16, 176]) | 1,154,453 (−3,837 [−14,009, +4,224]) | 143,990,309 (+2,262,283 [−1,177,554, +7,454,594]) |
| Student, behaviour cloning | 89,994 (−4,579 [−5,024, −4,150]) | 979,738 (−178,552 [−201,633, −157,605]) | – |
| Student, DAgger | 93,665 (−908 [−1,031, −789]) | 1,062,536 (−95,755 [−115,123, −77,514]) | – |
| Double DQN, five-seed average | 86,428 | 662,477 | 8,601,871 |

- **The Bayesian rule is already close to the best stopping rule for these beliefs.** The fitted rule matches it within noise (on L1 it is ahead by 0.1%), using 128 forecast paths instead of 512.
- **DAgger beats behaviour cloning on both levels, as the lecture predicts.** On L1 the validation score rose from 97,651 to 101,065 over four rounds; on L2_4 it rose from 1.08M to 1.16–1.19M and was not monotone (the last round dipped).
- **Double DQN's gap is a learning gap, not missing information.** A network on the same observation reaches 99% of the Bayesian policy on L1 and 92% on L2_4 from about 60,000 labelled steps, where Double DQN gets 91% and 57% from 200,000 steps of reward. The student needs the expensive expert, so this is not a like-for-like RL result.

### Ablations

The L1 ablation study uses seeds 42, 43, 44 (12 runs), the same 200,000-step curriculum and the tuned L1 hyperparameters of the corresponding algorithm. All four are evaluated on the full test:

| Ablation | Compared with | Question |
| --- | --- | --- |
| `ppo_hist` | main PPO (`min`) | Is memory engineered into the observation worth as much as an LSTM? |
| `dqn_min` | main DQN (`hist`) | How much is history worth to DQN? |
| `ppo_belief` | main PPO (`min`) | Does adding the Bayesian posterior help memoryless PPO? |
| `dqn_belief` | main DQN (`hist`) | Can the Bayesian posterior replace the price history for DQN? |

The belief observation is supplied by `BeliefObservationProvider` (`turnip/bayes/provider.py`): it runs the same Bayesian filter on public prices only and returns the four-pattern posterior plus the forecast's expected future maximum. The belief ablations use 32 predictive trajectories and prediction seed 0, deliberately below the 512 used by the Bayesian policy; they test whether a belief feature helps the RL agent, not whether a high-precision forecast helps. Ablation runs live in `results/train/ablations/<label>/seed<seed>/`. The `belief` observation is `min` plus the belief features; it does not contain the price history.

## Tuning protocol

Each of the 12 level × algorithm combinations has an Optuna TPE study with **50 completed trials**.

- Search spaces are in `configs/optuna/`, following spec sections 5.3–5.5.
- Each trial trains from scratch with seed 42 using the same `turnip.train.train_run` code as final training, and scores the primary metric on 500 validation episodes. The test split is never used for tuning.
- Trial budgets are 100,000 steps for DQN and PPO, 20,000 for Recurrent PPO on L0/L1, and 50,000 for Recurrent PPO on L2. These are shorter than the final budgets.
- One trial per study is a warm start from `configs/warmstart.json`.
- The L0 and L1 studies continue the version 1 studies (same protocol); the L2 studies are new.
- Interrupted or crashed trials are recorded as failed and do not count towards 50.

Studies are in `results/tuning/<level>/<algorithm>/`.

### Configuration selection

A tuning trial uses one seed and, for most algorithms, a shorter budget than final training. `scripts/select_configs.py` therefore retrains the three best distinct trials of each study with the final budget and curriculum on seeds 47, 48 and 49 (108 runs), and scores them on validation (2,000 weeks on L0/L1, 500 episodes on L2). The configuration with the highest mean over the three seeds is written to `selected_config.json` and used for final training; it differs from the study's best trial in 7 of the 12 cases. The test split is not read. Runs are saved in `results/selection/`.

## Bayesian kappa, calibration, and ABC

- **Kappa sweep.** `turnip/bayes/tune_kappa.py` evaluates `kappa` from 0.70 to 1.10 in steps of 0.05 on validation for each level, using the same policy that is evaluated on the test. It selects the best kappa per level and writes `results/bayes_kappa/summary.json`, `kappa_sweep.csv`, and plots. The final test reads this summary; if it is absent, the code falls back to kappa 0.9. The other Bayesian settings are in `configs/bayes.yaml` (512 trajectories, prediction seed 0, purchase sizing disabled).
- **Calibration.** `turnip/bayes/validation.py` simulates 20,000 weeks, runs the filter at every price prefix length 0..12, and compares mean predicted probability with empirical frequency in 10 bins. It reports expected calibration error per prefix in `results/bayes_validation/` (`calibration_summary.json`, `calibration_points.csv`, `calibration_ece.csv`, `calibration_curves.*`).
- **ABC comparison.** The same module runs exact-match rejection sampling on the first two selling prices with base 100, targeting 100,000 base-matched simulations, and compares the ABC posterior with the exact filter posterior on five observed prefixes (`results/bayes_validation/abc_validation.json`, `abc_comparison.*`). Posterior-sharpness checks are in the pytest suite.
- **Scope.** The Bayesian policy is a rule-aware heuristic, not an optimal-stopping solution. L3 (shared information between players), B2 (Longstaff–Schwartz approximation), and Bayesian purchase sizing are not part of the final comparison.

## Course connections

How the course topics appear in this project. "Not used" means a deliberate omission, not an oversight.

| Lectures | Used | Not used |
| --- | --- | --- |
| 1–2 Reward hypothesis, exploration | Step reward `delta_bells / B0`; the return identity; ε-greedy in DQN, entropy in PPO | UCB and Thompson sampling: each week has one stopping decision with a known structure, not a bandit |
| 3–4 MDPs, dynamic programming | γ tuned and compared; fitted backward induction (added) | Exact DP: the belief state is continuous |
| 5–6 Model-free prediction and control | Double DQN (Double Q-learning); off-policy replay | Tabular methods and eligibility traces |
| 7–8 Function approximation, deep RL | Target network, replay buffer, Double DQN, the deadly triad as a reason for seed spread | Prioritised replay, dueling heads, n-step targets |
| 9 Planning and models | The Bayesian policy plans by simulating 512 futures from a known model | Learned models, Dyna, MCTS |
| 10 Policy gradients | PPO (clipped trust region, learned baseline), Recurrent PPO | Continuous-action methods |
| 11 Learning about many things | The belief observation (a prediction as state); the belief ablations | Auxiliary losses, PopArt, distributional RL (e.g. QR-DQN for the heavy L2 tails) |
| 12 Learning from people | Behaviour cloning and DAgger from the Bayesian policy (added) | Inverse RL and RLHF: there is a reward and no human labeller |

## Installation and checks

Requires Python ≥ 3.10; this checkout's `.venv` uses Python 3.12.16. The pinned package versions are in `pyproject.toml` (numpy 2.5.5, gymnasium 1.4.0, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2, pyyaml 6.0.4, torch 2.15.0, stable-baselines3 2.9.2, sb3-contrib 2.9.2, optuna 5.1.0, tensorboard 2.22.0, pytest 9.2.0, ruff 0.17.6, python-docx 1.2.0, python-pptx 1.0.2).

On macOS/Linux:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,agents]"
```

The `agents` extra adds torch, Stable-Baselines3, sb3-contrib, Optuna, and TensorBoard and is required for the full test suite and for training; `.[dev]` alone covers the simulator, tests that do not need the RL stack, and the report builders. `make install` and `make install-agents` wrap these commands (`.[dev]` and `.[dev,agents]`). The Makefile defaults to `.venv/bin/python`; override it with `make PY=/path/to/python ...`.

Common checks (none of these run the full training, tuning, or final evaluation):

```bash
make test        # .venv/bin/python -m pytest
make lint        # ruff
make reference   # Gate 1 reference check, 200,000 weeks
```

If you are not using `make`:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m turnip.reference_check
```

`make eval-sets` caches deterministic `.npz` evaluation pools under `results/eval/`; the final runner rebuilds the same sets from their scenario seeds and does not require the cached files. `make baselines` runs the non-learning baselines on a chosen level/split.

## Reproducing experiments

Full pipeline (tuning → configuration selection → threshold sweep → training → kappa → validation references → evaluation → analysis):

```bash
make pipeline
```

With the saved studies, the version 3 run took 2 h 40 min on an 8-core laptop with `WORKERS=6` (about 1 h selection, 45 min training, 45 min evaluation); tuning from scratch takes additional hours. `WORKERS` sets the number of processes (default 8). Tuning resumes, and finished selection runs, training runs and evaluations are skipped, so it is safe to run again. The studies, selection runs, models and results are committed, so a clone skips them; to recompute a stage, move `results/tuning/`, `results/selection/`, `results/train/` or `results/final/` away first. On a small disk, `bash scripts/disk_guard.sh 3000 bash scripts/run_pipeline.sh` stops the run if free space drops below 3,000 MB. Logs are in `results/final/logs/`.

Single steps:

```bash
make sweep                                   # threshold sweep (validation)
make kappa                                   # Bayesian kappa sweep (validation)
make train ALGO=ppo LEVEL=L1 SEED=42         # one policy with the tuned config
.venv/bin/python scripts/tune_all.py         # all studies up to 50 trials
.venv/bin/python scripts/select_configs.py   # top-3 configurations on 3 seeds
.venv/bin/python scripts/train_all.py --phase all
make evaluate                                # needs the trained models
.venv/bin/python scripts/validation_references.py
.venv/bin/python scripts/analyze.py
```

The course-inspired additions run separately (about 25 minutes with six workers) and skip finished results:

```bash
.venv/bin/python scripts/extras.py --workers 6
```

Bayesian calibration and ABC are not part of the pipeline:

```bash
.venv/bin/python -m turnip.bayes.validation calibration --n-weeks 20000 --workers 8 --output-dir results/bayes_validation
```

```bash
.venv/bin/python -m turnip.bayes.validation abc --target-base-matches 100000 --workers 8 --output-dir results/bayes_validation
```

## Where results live

- **Current results:** `results/final/` with `tables/`, `figures/`, `policies/<level>/<policy>/`, the frozen manifest and logs.
- **Tuning:** `results/tuning/<level>/<algorithm>/`.
- **Selection:** `results/selection/` and each study's `selected_config.json`.
- **Training:** `results/train/`, including the final and ablation `model.zip` files.
- **Extras:** `results/extras/<level>/<policy>/` and `results/extras/summary.csv`. `results/extras/behaviour_L1.json` (selling times and profit by pattern on L1) is written by `python scripts/behaviour_analysis.py`.
- **Validation artifacts:** `results/bayes_kappa/`, `results/threshold_sweep/`, `results/bayes_validation/`.
- **Archive:** `archive/v1/` (first full run), `archive/v2/` (second run; its model files are not in git) and `archive/pilots/` (earlier experiments). Saved files there may still contain their old paths.
- **Report and slides:** `report/` (DOCX and PPTX built from `results/final/`).

## Known limitations

- **Design choices saw earlier test results.** See [What changed between versions](#what-changed-between-versions). The version 3 test weeks are new.
- **Training is unstable for some seeds.** L0 PPO seed 44 is far below its other seeds, and L2 seed means differ by large factors. No seed is dropped.
- **Tuning uses one training seed and short trials.** Selection re-checks only the three best trials, on three seeds, so the choice is still noisy.
- **Five training seeds is a small sample.** Paired bootstrap intervals cover episode variation for the saved policies, not training-seed variation.
- **Algorithm comparisons are not a single controlled contrast.** DQN uses `hist` while PPO variants use `min`; tuned hyperparameters differ; L2 observations log-scale inventory and cash; all runs use one environment.
- **No inventory limit.** Multi-week wealth compounds far beyond what the game allows, so L2 means are heavy-tailed. Read medians alongside means.
- **Modelling and references.** The simulator is a stationary model of the decoded price procedure, without fees, multiplayer trading or the first-purchase rule. The Bayesian policy is a heuristic, not proven optimal. Hindsight is privileged.
- **Scope.** L3 (information sharing), B2 (approximate dynamic programming) and Bayesian purchase sizing are not included. L0 is a sanity level only.

## Repository layout

```text
turnips-simulator/
├── README.md, pyproject.toml, Makefile
├── configs/              # environment, agents, Bayesian, Optuna spaces, warm starts
├── turnip/               # package: generator, env, metrics, train, tune, evaluate
│   ├── baselines/  bayes/  agents/
├── scripts/              # experiment pipeline, extras.py
├── tests/
├── results/
│   ├── final/            # current held-out test, tables, figures
│   ├── tuning/  selection/  train/  bayes_kappa/  threshold_sweep/  bayes_validation/
├── archive/              # versions 1 and 2, pilots
├── report/               # version 3 report and slides, and their builders
└── Documents/            # implementation spec
```

`turnip/` contains the simulator, baselines, Bayesian filter, and evaluation infrastructure. `turnip/agents/` contains the RL wrappers and curriculum transfer. Importing `turnip` or `turnip.agents` does not import torch; the training and tuning entry points do.
