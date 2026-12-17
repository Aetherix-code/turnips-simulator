# Turnip Market RL

A reinforcement-learning project on the *Animal Crossing: New Horizons* turnip market for *Introduction to Reinforcement Learning* (Dr. Teddy Lazebnik).

The agent decides how many turnips to buy on Sunday and when to sell them across twelve selling slots, Monday morning through Saturday afternoon. The week's price pattern is hidden, and unsold turnips spoil after Saturday afternoon. Learned policies are compared with a threshold rule, a Bayesian filter that knows the price rules, and a privileged hindsight policy that sees future prices.

The implementation plan is `Documents/TURNIP_RL_IMPLEMENTATION_SPEC_EN.md`. The authoritative full-spec experiment lives in `results/eval/final_full_spec_20261216/`; its tables feed the formatted report `report/report.pdf` (editable source `report/report.docx`). The earlier pilot in `results/eval/final_heldout_test_l1_l2_20261213/` and the earlier report source `Documents/FINAL_REPORT_SOURCE_EN.md` are superseded; see [Known limitations](#known-limitations).

Reading the saved results does not require training or tuning. The training, tuning, and evaluation commands below are for reproducing the final run or starting new experiments.

## Project summary

The turnip market is a short optimal-stopping problem with a hidden state. A simple price-threshold rule already makes money, and a seller who sees the week's future prices makes more. The project asks how close RL agents get to a Bayesian seller that knows the generator, when the RL agents receive neither the pattern nor the generation rules, and how much memory and belief features are worth.

Two horizons are reported:

- **Week level (L0, L1).** One week. The primary metric is mean weekly trading profit. L0 reveals the hidden pattern and is a sanity level.
- **Multi-week (L2_4, L2_12).** Four or twelve consecutive weeks. Wealth and the pattern transition carry across weeks. The primary metric is mean terminal wealth; trading profit is reported separately as terminal wealth minus the 100,000 starting cash minus external income.

The repository contains the simulator and its validation checks, the reference policies, Double DQN, memoryless PPO and Recurrent PPO, Optuna tuning and its saved studies, Bayesian kappa tuning and calibration/ABC validation, a threshold sweep, five-seed final training, full-size held-out test evaluation, paired bootstrap analysis, L1 observation ablations, and report and slide builders.

## Simulator and validation

### Market mechanics

Daisy Mae's Sunday price is an integer drawn uniformly from 90 to 110. It is also the base for the week's twelve sell prices at Nook's Cranny. The slot price is `int(float32(multiplier * base) + float32(0.99999))`.

The hidden pattern is one of four: fluctuating (0), large spike (1), constantly decreasing (2), or small spike (3). The next week's pattern depends on the previous week through the transition matrix from the decoded game code; the first week draws its previous pattern from the stationary distribution. The in-game "first purchase forces a small spike" rule is not simulated, and neither are inventory limits, fees, or trades between players. The environment is stationary.

The generator follows the reverse-engineered game procedure: Ninji's reverse engineering, Treeki's `TurnipPrices::calculate()` (<https://gist.github.com/Treeki/85be14d297c80c8b3c0a76375743325b>), and the mcpower pattern notes (<https://mcpower.github.io/turnips/info>). The code was rewritten for this project. This is a modelling assumption about that procedure, not a claim about every retail copy or game update. Background: prior work on Bayesian estimation and a Kelly strategy for the market (<https://xn--2-umb.com/20/animal-crossing>), and Sutton & Barto.

### Simulator acceptance checks

- **Reference check (`turnip/reference_check.py`, Gate 1).** On 200,000 generated weeks (default seed 12345), it checks the per-slot mean price-to-base ratios, the hindsight bound, the share of weeks with a price of at least twice the base, the fixed-Wednesday rule, the best threshold rule, the stationary pattern frequencies, the transition-row sums, the maximum price ceiling, monotonicity of the constantly-decreasing pattern, and that the environment, policies, and metrics reproduce the analytic values on a fixed evaluation set. Ratio checks use tolerance ±0.02 (stationary shares ±0.006; best theta ±0.1; environment consistency 1e-6). Run with `make reference` or `.venv/bin/python -m turnip.reference_check`.
- **Pytest suite (`tests/`).** Covers generator invariants, Gymnasium `check_env`, determinism, L0/L1/L2 environments, observations, evaluation sets, metrics, baselines, the Bayesian filter and policy, Double DQN and PPO wrappers, tuning-sampling rules, and the spec extensions. Run with `make test`.
- **Fixed splits.** Scenario sets are built deterministically from disjoint split bases: train 1000, validation 2000, test 9001. A scenario seed is `split_base * 100 + n_weeks`; for example test seeds are 900101 (L0/L1), 900104 (L2, 4 weeks) and 900112 (L2, 12 weeks), and validation seeds are 200001, 200004 and 200012. Every policy is evaluated on the same fixed episodes (common random numbers).
- **Bayesian filter validation.** Calibration over 20,000 weeks and an ABC comparison, plus a unit test that the posterior is sharp after a full week; see [Bayesian kappa, calibration, and ABC](#bayesian-kappa-calibration-and-abc).

## Levels

Report keys are `L0`, `L1`, `L2_4` and `L2_12`; they are the keys in `configs/env.yaml` and in `turnip.evaluate.LEVELS`. The Gymnasium environment has levels `L0`, `L1` and `L2`; both L2 report keys use `level="L2"` with `n_weeks` 4 or 12, and `L2` is an alias for `L2_4` in the training environment builder.

| Report key | Episode | Decisions | Main observation | Final training | Held-out test size |
| --- | --- | --- | --- | --- | --- |
| `L0` | One week, hidden pattern revealed | 13 | `pattern_known` (all agents) | Curriculum, 100,000 steps | 10,000 weeks (same weeks as L1) |
| `L1` | One week, hidden pattern | 13 | `hist` for DQN; `min` for PPO and Recurrent PPO | Curriculum, 200,000 steps | 10,000 weeks |
| `L2_4` | Four weeks, wealth and pattern transition carry over | 52 | `hist` for DQN; `min` for PPO and Recurrent PPO | Direct, 200,000 steps | 2,000 episodes |
| `L2_12` | Twelve weeks, wealth and pattern transition carry over | 156 | `hist` for DQN; `min` for PPO and Recurrent PPO | Direct, 200,000 steps | 2,000 episodes |

- Initial wealth is `B0 = 100000` bells. In L2, `B0 // 20 = 5000` bells are paid at the start of weeks 2..N: 15,000 over four weeks and 55,000 over twelve. A policy that never buys ends at 115,000 (L2_4) or 155,000 (L2_12), with trading profit 0.
- `auto_liquidate_last_slot` is false by default; the environment does not auto-liquidate on Saturday afternoon, and unsold turnips spoil at the end of each week.
- L0 is a sanity check: it gives the agent the true pattern and is not a deployable policy. The reported L0 test uses the same one-week test weeks as L1 because the scenario seed depends only on the horizon.

## Agents and reference policies

### RL agents

- **Double DQN** (`turnip/agents/double_dqn.py`, `dqn.py`). A subclass of Stable-Baselines3 `DQN` whose bootstrap target is `y = r + gamma * Q_target(s', argmax_a Q_online(s', a))`: the online network selects the next action and the target network evaluates it. The replay buffer, target network, epsilon-greedy decay, Huber loss, Adam, and target update interval remain the library implementations. The main observation is `hist`; `min` is an ablation. Tuned gamma is 0.99 on L0/L1 and 1.0 on L2.
- **Memoryless PPO** (`turnip/agents/ppo.py`). Stable-Baselines3 `PPO` with `MlpPolicy` and the `min` observation.
- **Recurrent PPO** (`turnip/agents/ppo_recurrent.py`). `sb3_contrib.RecurrentPPO` with `MlpLstmPolicy` and the same `min` observation as memoryless PPO. LSTM hidden size, layer count, and the critic-LSTM switch are tuned; the tuned configurations are saved in each `best_config.json`. The recurrent state is reset at the start of an episode and carried across week boundaries inside an L2 episode. Save/load includes a predict-integrity guard.

Training runs use CPU, one environment, and one torch thread. Evaluation uses deterministic actions (`predict(..., deterministic=True)`), and the recurrent state is reset at the start of each evaluation episode. Each worker replays one episode at a time; the final runner parallelizes across policies and Bayesian chunks with worker processes.

### Reference policies

- **Random.** Uniform action at every decision point, seeded per episode.
- **Fixed slot.** Buys the full budget on Sunday and sells everything at one fixed slot, swept over all 12 slots.
- **Threshold.** Buys the full budget on Sunday; sells everything at the first slot where `price / base >= theta`, otherwise at Saturday afternoon. `theta` is selected on the validation split by a grid search from 1.0 to 3.0 in steps of 0.05 over 10,000 L1 validation weeks, maximizing mean profit ratio. The selected value is in `results/eval/threshold_sweep_20261216/summary.json`.
- **Bayesian B1 (and A/B).** A filter over the four patterns and 72 discrete configurations (pattern 0: 56, pattern 1: 7, pattern 2: 1, pattern 3: 8), with exact/near-exact price likelihoods, a grid over the decreasing rate, and integration over the small-spike peak scale. It forecasts with 512 predictive trajectories. B1 sells everything when `price >= kappa * E[maximum of strictly later slots]`, sells the remainder on Saturday afternoon, and buys the full budget on Sunday (purchase sizing is disabled). `kappa` is selected per level on validation over 0.70–1.00 in steps of 0.05. On L0/L1 the reference is B1; on L2, Bayesian A resets to the stationary prior every week and Bayesian B carries the pattern posterior across weeks through the transition matrix. This is a heuristic whose optimality is not proven; it is not a dynamic-programming solution.
- **Hindsight (privileged).** Buys the full budget and sells everything at the maximum future price of the week, which it reads from `info["privileged"]`. It is not deployable and is not a universal optimal upper bound.
- **L0 reference check.** L0 is itself the known-pattern sanity check for all three RL agents.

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

A `log` reward mode (weekly log-return on wealth) exists in the environment but was not the final training objective. Gamma was tuned over `{0.99, 1.0}`: the selected DQN configurations use 0.99 on L0 and L1 and 1.0 on L2; all PPO and Recurrent PPO runs use 1.0.

## Full experiment protocol

The full-spec experiment is orchestrated by `results/eval/final_full_spec_20261216/run_pipeline.sh`. The final test numbers come from `results/eval/final_full_spec_20261216/tables/` and are presented in `report/report.pdf`; a short headline summary follows.

- **Final training.** 4 levels × 3 algorithms × 5 training seeds (42, 43, 44, 45, 46) = 60 runs, trained from the saved Optuna best configurations. L0 and L1 use a two-stage curriculum of equal halves (selling-only, then unrestricted): L1 is 100,000 + 100,000 = 200,000 steps and L0 is 50,000 + 50,000 = 100,000. L2_4 and L2_12 use direct training for 200,000 steps. PPO environment-step counters round up to a whole rollout (for example 200,192 or 200,064); DQN uses exact environment steps. Models, configurations, summaries, and learning curves live in `results/train/final/<level>/<algorithm>/seed<seed>/`.
- **Held-out test.** L0: 10,000 weeks; L1: 10,000 weeks; L2_4: 2,000 episodes; L2_12: 2,000 episodes. Evaluation is deterministic and every policy replays the same fixed episodes. Test scenario seeds are 900101 (L0/L1), 900104 (L2_4) and 900112 (L2_12). The runner writes `frozen_evaluation_manifest.json` (policy specs, model paths and SHA-256 hashes, test sizes, bootstrap settings, threshold theta), `policy_specs.json`, and `test_scenario_metadata.json` (scenario seeds, pattern counts, price/pattern hashes) before evaluating.
- **References on the test.** Random, hindsight, all 12 fixed-slot policies, the validation-selected threshold rule, and Bayesian B1 (L0/L1) or Bayesian A and B (L2) are evaluated on every level on the same test episodes. L2 B uses the validation-selected kappa and the propagated posterior; A resets weekly.
- **Metrics and inference.** Primary mean, median, sample SD, losing-episode share, CVaR of the worst 5%, purchase frequency and purchase fraction, ROI (total profit / total spent), ratios to the Bayesian reference and to hindsight, and paired episode differences with 95% percentile bootstrap intervals (2,000 resamples, seed 9001). Paired comparisons are reported per seed and equal-weight across seeds for the main five-seed policies, for Recurrent PPO versus memoryless PPO, for Bayesian B versus A on L2, and for each ablation versus its matching main policy (seeds 42–44). Learning efficiency is the first environment step at which a validation learning curve reaches 95% of its final validation value and 95% of the Bayesian validation value (curves are evaluated every 20,000 steps on 500 validation episodes for L0/L1 and 100 for L2, with validation references saved separately). Training and evaluation costs are in `training_cost.csv`.
- **Checks written by analysis.** `ordering_check.json` records whether `random < best fixed < threshold <= Bayesian < hindsight` holds per level; `gate2_checks.json` records the L0 closeness ratio, the L1 DQN-versus-threshold and Recurrent-versus-memoryless-PPO paired checks, and seed purchase counts.

### Headline results (full test)

- **L0 (known pattern):** PPO 90,603 (93.1% of Bayesian B1 97,320), DQN 86,159, Recurrent PPO 79,321; all three L0 ratios to Bayesian are above 0.80.
- **L1 (one hidden week):** DQN 80,632 (82.9% of Bayesian B1), Recurrent PPO 78,801, PPO 63,232. All 15 L1 seed policies purchase. DQN beats the threshold rule by 25,524 [24,507, 26,535]; Recurrent PPO beats memoryless PPO by 15,569 [14,898, 16,227].
- **L2_4:** DQN 763,773 (61.6% of Bayesian B 1,240,316), PPO 271,367, Recurrent PPO 135,265; threshold 384,880. Only 2/5 PPO and 2/5 Recurrent PPO seeds purchase.
- **L2_12:** DQN 3,791,213 (3.1% of Bayesian B 122,307,912), PPO 2,368,658, Recurrent PPO 565,242; threshold 2,566,756. DQN purchases on 5/5 seeds, PPO on 3/5, Recurrent PPO on 2/5.
- **Ablations (L1, three seeds):** PPO+hist versus PPO = +13,974 [13,252, 14,730]; DQN min versus DQN hist = -42,688 [-43,592, -41,792]. The belief ablations were trained but excluded from the full test.
- **Learning efficiency:** 60/60 seed-level validation curves reach 95% of their own final value; 9/60 reach 95% of the Bayesian validation value (all on L0).

### Ablations

The L1 ablation study uses seeds 42, 43, 44 (three seeds, so 12 ablation runs in total), the same 200,000-step curriculum and the tuned L1 hyperparameters of the corresponding algorithm. Only the two `hist`/`min` ablations are part of the full-test comparison; the two belief ablations are trained and saved but excluded from the full test (see the limitation below):

| Ablation | Compared with | Question |
| --- | --- | --- |
| `ppo_hist` | main PPO (`min`) | Is memory engineered into the observation worth as much as an LSTM? |
| `dqn_min` | main DQN (`hist`) | How much is history worth to DQN? |
| `ppo_belief` | main PPO (`min`) | Does adding the Bayesian posterior help memoryless PPO? |
| `dqn_belief` | main DQN (`hist`) | Does adding the Bayesian posterior help DQN? |

The belief observation is supplied by `BeliefObservationProvider` (`turnip/bayes/provider.py`): it runs the same Bayesian filter on public prices only and returns the four-pattern posterior plus the forecast's expected future maximum. The belief ablations use 32 predictive trajectories and prediction seed 0, deliberately below the 512 used by the Bayesian policy; they test whether a belief feature helps the RL agent, not whether a high-precision forecast helps. Ablation runs live in `results/train/ablations/<label>/seed<seed>/`. The two `hist`/`min` ablations are evaluated in the same final test as the main policies and are compared by paired episode differences (`kind=ablation_*` in `paired_comparisons.csv`); the two belief ablations are not in the full-test comparison.

Known limitation: in the saved belief ablations, `BeliefObservationProvider` returned the forecast maximum in price units while the observation block expects a ratio; the feature was clipped to its upper bound and became nearly constant. Those two ablations therefore mainly test the four-pattern posterior feature and are excluded from the full-test comparison. A follow-up should return `expected_maximum / base`, retrain the two belief ablations, and evaluate them on the full test.

## Tuning protocol (time-limited)

Each of the 12 combinations of 4 levels × 3 algorithms has an Optuna TPE study:

- The search spaces are in `configs/optuna/dqn.yaml`, `configs/optuna/ppo.yaml`, and `configs/optuna/ppo_rec.yaml`, following spec sections 5.3–5.5. PPO and Recurrent PPO sample valid `(n_steps, batch_size)` pairs with `n_steps` covering at least one episode and divisible by `batch_size`.
- Each trial trains from scratch with training seed 42, using the same `turnip.train.train_run` code as final training, and scores the primary validation metric on a fixed validation slice: 500 episodes for L0/L1 and 100 for L2. The test split is never used for tuning.
- Trial budgets are 100,000 environment steps for DQN and PPO, 20,000 for Recurrent PPO on L0/L1, and 50,000 for Recurrent PPO on L2.
- One trial per study is enqueued as a warm start from the earlier phase's frozen configuration (`results/eval/multiseed_confirmation_seeds42_43_44_20261213/frozen_configs.json`, when present); TPE samples the rest.
- The planned search was 50 trials per study. **The searches were time-limited: none of the 12 studies completed the planned 50 trials.** The recorded counts (from each study's `best_config.json`, where `time_limited` is true and `n_trials_planned` is 50) are:

| Level | DQN | PPO | Recurrent PPO |
| --- | --- | --- | --- |
| L0 | 8/50 | 32/50 | 9/50 |
| L1 | 8/50 | 29/50 | 9/50 |
| L2_4 | 8/50 | 31/50 | 1/50 |
| L2_12 | 8/50 | 30/50 | 3/50 |

The L2 Recurrent PPO studies therefore have very sparse search records, especially L2_4 (1 completed trial); the selected configurations were still retrained at the full final budgets. An interrupted trial in each study is recorded as failed by `results/tuning/finalize_partial.py`; `study.db`, `study.json`, `trials.csv`, `best_config.json`, `optimization_history.*`, and `parameter_importance.*` are kept under `results/tuning/<level>/<algorithm>/`. The launch script is `results/tuning/run_all_tuning.sh`; the per-study logs are under `results/tuning/logs/`.

After tuning, the best effective configuration was retrained from scratch on seeds 42–46. Tuning is validation-only and the final test is separate.

## Bayesian kappa, calibration, and ABC

- **Kappa sweep.** `turnip/bayes/tune_kappa.py` evaluates `kappa` from 0.70 to 1.00 in steps of 0.05 on validation: 200 episodes for L1 (L0 reuses the L1 result), 100 for L2_4, and 100 for L2_12, using B1 on L0/L1 and B on L2. It selects the best kappa per level and writes `results/eval/bayes_kappa_20261216/summary.json`, `kappa_sweep.csv`, and plots. The final test reads this summary; if it is absent, the code falls back to kappa 0.9. The other Bayesian settings are in `configs/bayes.yaml` (512 trajectories, prediction seed 0, purchase sizing disabled).
- **Calibration.** `turnip/bayes/validation.py` simulates 20,000 weeks, runs the filter at every price prefix length 0..12, and compares mean predicted probability with empirical frequency in 10 bins. It reports expected calibration error per prefix in `results/bayes_validation/` (`calibration_summary.json`, `calibration_points.csv`, `calibration_ece.csv`, `calibration_curves.*`).
- **ABC comparison.** The same module runs exact-match rejection sampling on the first two selling prices with base 100, targeting 100,000 base-matched simulations, and compares the ABC posterior with the exact filter posterior on five observed prefixes (`results/bayes_validation/abc_validation.json`, `abc_comparison.*`). Posterior-sharpness checks are in the pytest suite.
- **Scope.** The Bayesian policy is a rule-aware heuristic, not an optimal-stopping solution. L3 (shared information between players), B2 (Longstaff–Schwartz approximation), and Bayesian purchase sizing are not part of the final comparison.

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

The commands below train, tune, or evaluate; they are long on CPU and are not needed to read the saved results. All scripts assume this checkout's `.venv`; `run_pipeline.sh` and `run_all_tuning.sh` contain an absolute `cd /Users/dalit/Developer/turnips-simulator` line, so edit that line if the repository is cloned elsewhere.

**Threshold sweep (validation, no training):**

```bash
make sweep
# or: .venv/bin/python results/eval/threshold_sweep_20261216/run_sweep.py
```

**Bayesian validation (no training):**

```bash
make kappa
.venv/bin/python -m turnip.bayes.validation calibration --n-weeks 20000 --workers 8 --output-dir results/bayes_validation
.venv/bin/python -m turnip.bayes.validation abc --target-base-matches 100000 --workers 8 --output-dir results/bayes_validation
```

**Tuning.** To reproduce all 12 studies, run `results/tuning/run_all_tuning.sh` (8 parallel workers, 50 planned trials per study; the saved studies were stopped early by the compute budget, while a fresh run attempts all 50 planned trials). `turnip.tune` refuses to overwrite an existing `study.db`, so use a fresh output tree or remove old study directories first. For one study, use the CLI or Make target:

```bash
.venv/bin/python -m turnip.tune --algorithm ppo --level L1 --n-trials 50 --output-dir results/tuning/L1/ppo
# or: make tune ALGO=ppo LEVEL=L1 N_TRIALS=50
```

`turnip.tune` defaults to the trial budgets and validation sizes described above and saves the best effective configuration, trial table, study database, optimization history, and parameter importance under `--output-dir`. If a study is time-limited or interrupted, run `.venv/bin/python results/tuning/finalize_partial.py`; it records `n_trials_completed`/`n_trials_planned`, marks interrupted trials as failed, and writes the same artifacts.

**Training.** One policy with the tuned config:

```bash
make train ALGO=ppo LEVEL=L1 SEED=42
# or: .venv/bin/python -m turnip.train --algorithm ppo --level L1 --seed 42 \
#       --hyperparams results/tuning/L1/ppo/best_config.json \
#       --output-dir results/train/manual/L1/ppo/seed42
```

All 60 final runs plus the 12 ablations (completed runs are skipped):

```bash
.venv/bin/python results/eval/final_full_spec_20261216/run_training.py --phase all --workers 8
```

**Evaluation.** All final policies, references, and the two `hist`/`min` ablations on the full test sets (completed policy directories are skipped; the manifest is rewritten first). The two belief ablations are intentionally not in the final evaluation:

```bash
make evaluate
# or: .venv/bin/python results/eval/final_full_spec_20261216/run_final_eval.py --workers 8
```

The single-policy CLI is `python -m turnip.evaluate --spec <spec.json> --split validation --out <dir>`.

**Analysis and report.** After `run_final_eval.py` and `run_validation_references.py`, run:

```bash
.venv/bin/python results/eval/final_full_spec_20261216/run_validation_references.py
.venv/bin/python results/eval/final_full_spec_20261216/run_analysis.py
make report
```

`make report` runs `report/build_figures.py`, `report/build_report.py`, and `report/build_slides.py`; it rebuilds `report/figures/`, `report/report.docx`, and `report/slides.pptx` from the final tables and validation artifacts. Export the DOCX to PDF to refresh `report/report.pdf`. `make evaluate` runs only the evaluation stage; the full pipeline also builds tables, figures, and the report.

**Full pipeline.** With the 12 tuning studies already present under `results/tuning/`:

```bash
bash results/eval/final_full_spec_20261216/run_pipeline.sh
```

The script waits for all 12 `best_config.json` files, then runs the threshold sweep, final training, kappa tuning, validation references, final evaluation, analysis, calibration, ABC, report figures, report, and slides. Logs are written to `results/eval/final_full_spec_20261216/logs/`. It can run for a long time; do not start it without the tuning artifacts, since the initial wait polls for them.

## Where results, report, and slides live

- **Authoritative final test:** `results/eval/final_full_spec_20261216/`
  - `tables/`: `per_policy.csv`, `all_summaries.json`, `across_seeds.csv`/`.json`, `paired_comparisons.csv`/`.json`, `learning_efficiency*.csv`/`.json`, `ordering_check.json`, `gate2_checks.json`, `tuning_summary.csv`, `training_cost.csv`.
  - `figures/`: per-level primary-outcome bars, validation learning curves, and paired-effect forests for `l0`, `l1`, `l2_4w`, `l2_12w`, plus `l1_ablations`.
  - `policies/<level>/<policy>/`: `summary.json` and `episodes.csv.gz` for every evaluated policy/reference. `validation_policies/` and `validation_references.json` hold the validation reference runs used for learning efficiency.
  - `frozen_evaluation_manifest.json`, `policy_specs.json`, `test_scenario_metadata.json`, `runtime.json`, and `logs/`.
- **Report and slides:** `report/report.pdf` (19-page PDF export of `report/report.docx`), `report/slides.pdf` (16-slide export of `report/slides.pptx`), `report/figures/`, and the builders `report/build_figures.py`, `report/build_report.py`, `report/build_slides.py`. The report's numbers are read from the final tables and validation artifacts above; `make report` regenerates the figures, DOCX, and PPTX.
- **Tuning:** `results/tuning/<level>/<algorithm>/` and `results/tuning/logs/`.
- **Training:** `results/train/final/<level>/<algorithm>/seed<seed>/` and `results/train/ablations/<label>/seed<seed>/` (plus `results/train/manual/` for `make train`). Model `.zip` files are gitignored and reproducible from the saved configs; paths and hashes for the final checkpoints are in the frozen manifest.
- **Bayesian validation:** `results/eval/bayes_kappa_20261216/` and `results/bayes_validation/`.
- **Threshold sweep:** `results/eval/threshold_sweep_20261216/`.
- **Superseded or historical:** `results/eval/final_heldout_test_l1_l2_20261213/` (pilot: 500 L1 weeks, 200 L2_4 episodes), `results/eval/multiseed_confirmation_seeds42_43_44_20261213/` (earlier three-seed confirmation), earlier validation searches under `results/eval/l2_*` and `results/eval/l1_preliminary_unified_20261212/`, and `results/smoke/` (short smoke runs, including a preserved failure). `Documents/FINAL_REPORT_SOURCE_EN.md` is an earlier factual source keyed to the pilot. Do not use those for final numbers; use the final tables and `report/report.pdf`.

## Known limitations

- **Tuning was time-limited.** The planned 50 trials per study were not completed; the recorded completed counts range from 1 to 32 (see the table above), with L2 Recurrent PPO especially sparse (1/50 on L2_4, 3/50 on L2_12). The selected configurations were retrained at full budgets, but they are the best of a truncated search, not a converged hyperparameter optimum. Each trial also uses one training seed (42), short trial budgets, and 500/100 validation episodes, so the validation objective is noisy.
- **Five training seeds is a small sample.** Across-seed standard deviations describe seeds 42–46 only. Paired bootstrap intervals describe scenario/episode variation for the fixed saved policies and seeds; they are not training-seed confidence intervals. The earlier phase used only three seeds; that confirmation is superseded.
- **The held-out test is not fully blind to the pilot.** The earlier pilot used the first 500 L1 weeks and first 200 L2_4 episodes generated from the same scenario seeds (900101 and 900104) as the full test. Because the full test extends those same seeded streams to 10,000 weeks and 2,000 episodes, its first 500 L1 weeks and 200 L2_4 episodes were already exposed in the pilot; L0 also uses the L1 test weeks, so its first 500 weeks overlap too. The final experiment uses the full 10,000/2,000 pools, retrains all final policies from scratch from tuned configurations on seeds 42–46, and adds L2_12 (seed 900112, not in the pilot), but the test is therefore not a pristine first look at every episode.
- **Algorithm comparisons are not a single controlled contrast.** L0/L1 use the curriculum while L2 uses direct training; DQN uses `hist` while PPO uses `min`; tuned hyperparameters differ by level and algorithm; tuned DQN uses gamma 0.99 on L0/L1 while other runs use 1.0; L2 observations log-scale inventory and cash; and all runs use one environment rather than the 16–64 parallel PPO environments suggested in the plan. The observation ablations and paired seed-level comparisons narrow some of these gaps but do not remove them.
- **Seed failures are retained.** Some seeds may fail to learn to purchase; no seed is dropped after the test, so a no-trade seed contributes its no-trade outcome (trading profit 0; terminal wealth 115,000 or 155,000) to the across-seed mean. Purchase counts and per-seed means are in `across_seeds.json` and the report.
- **Modelling and reference limitations.** The simulator is a stationary model of the decoded price procedure, with no inventory limits, fees, multiplayer trading, or first-purchase rule. The Bayesian policy is a rule-aware heuristic, not proven optimal, and its L2 purchase sizing is disabled. Hindsight is privileged and not a universal upper bound. The belief ablation uses a 32-trajectory forecast rather than the policy's 512.
- **Scope.** L3 (information sharing between players), B2 (approximate dynamic programming), and Bayesian purchase sizing are not part of the final experiment. L0 is a sanity level only.

## Repository layout

```text
turnips-simulator/
├── README.md
├── pyproject.toml               # package metadata and pinned dependencies
├── Makefile                     # install, test, reference, sweep, kappa, train, tune, evaluate, report
├── configs/
│   ├── env.yaml                 # environment defaults, levels, splits, eval-set sizes
│   ├── dqn.yaml, ppo.yaml, ppo_rec.yaml
│   ├── bayes.yaml               # Bayesian policy and kappa-sweep settings
│   └── optuna/                  # Optuna search spaces
├── turnip/
│   ├── price_generator.py       # validated game price generator
│   ├── env.py, obs.py, config.py
│   ├── eval_sets.py, metrics.py, rollout.py, policy.py
│   ├── reference_check.py       # Gate 1 checks
│   ├── tune.py, train.py, evaluate.py
│   ├── baselines/               # random, fixed slot, threshold, hindsight
│   ├── bayes/                   # filter, prediction, policy, provider, kappa tuning, validation
│   └── agents/                  # Double DQN, PPO, Recurrent PPO, curricula, wrappers
├── tests/                       # pytest
├── results/
│   ├── eval/final_full_spec_20261216/   # authoritative final test and pipeline
│   ├── eval/threshold_sweep_20261216/
│   ├── eval/bayes_kappa_20261216/
│   ├── bayes_validation/                # calibration and ABC
│   ├── tuning/                          # 12 Optuna studies and logs
│   ├── train/                           # final five-seed runs and L1 ablations
│   ├── eval/final_heldout_test_l1_l2_20261213/  # superseded pilot
│   └── smoke/                           # historical smoke runs
├── report/                      # builders, figures, report.docx, report.pdf, slides.pptx
└── Documents/                   # implementation spec and superseded report source
```

`turnip/` contains the simulator, baselines, Bayesian filter, and evaluation infrastructure. `turnip/agents/` contains the RL wrappers and curriculum transfer. Importing `turnip` or `turnip.agents` does not import torch; the training and tuning entry points do.
