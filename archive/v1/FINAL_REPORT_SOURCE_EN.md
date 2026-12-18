# Final Report Source (English)

> **Superseded.** This file is the factual source for the earlier 500/200
> pilot. The current full-spec experiment is documented in `report/report.pdf`
> (editable source `report/report.docx`) and its tables live in
> `results/eval/final_full_spec_20261216/tables/`. Statements below that say
> Optuna tuning, L0, L2_12, five seeds, ablations, full-size testing, or Double
> DQN were not part of the completed experiment describe that earlier phase
> only; the final implementation has them. The pilot is retained for history.

This file is a factual source for the course report. It is not the formatted 8–20 page report. Every number below was read from a saved artifact. Paths are relative to the repository root.

The experimental phase is finished. This document does not request more training or more evaluation.

Sources of authority:

- Official course guideline: `final_project.pdf` on the Desktop (Dr. Teddy Lazebnik, 1 October 2024). It is not stored in this repository.
- Internal implementation plan: `Documents/TURNIP_RL_IMPLEMENTATION_SPEC_EN.md`.
- An approved proposal file was not found in the repository. The internal plan says the proposal used the phrase "Bayesian inference with dynamic programming." The implemented policy is the heuristic B1, not dynamic programming.
- Final test numbers: `results/eval/final_heldout_test_l1_l2_20261213/`.
- Three-seed validation confirmation: `results/eval/multiseed_confirmation_seeds42_43_44_20261213/`.

## 1. Project Overview

### Motivation

The Animal Crossing turnip market is a one-week selling problem with a hidden price pattern, plus a multi-week version in which cash and the pattern transition carry forward. A threshold on the public price ratio already earns a positive average profit. A seller who sees the week's future prices earns more. The project compares learned policies that do not receive the pattern or the generation rules with a Bayesian seller that does know the rules.

### Research objectives

- Build a stationary simulator of the decoded price procedure and check it against the reference distribution.
- Train standard DQN, memoryless PPO, and Recurrent PPO on L1 and L2.
- Compare them with a threshold rule, a Bayesian heuristic, and privileged full-buy hindsight.
- Freeze the configurations before the held-out test and report all three training seeds.

### Research questions

These are the questions the experiments can speak to. The answers in section 7 separate measurements from hypotheses.

1. On a held-out week, do the frozen L1 policies earn a higher mean weekly trading profit than the threshold rule, and how do they compare with Bayesian B1?
2. On held-out four-week episodes, do the frozen L2 policies finish with higher mean terminal wealth than the threshold rule, and how do they compare with Bayesian A and Bayesian B?
3. After a validation search on one seed, do the other two training seeds purchase at all?
4. On the matched L2 test episodes, does carrying the Bayesian posterior across weeks change mean terminal wealth relative to resetting the prior each week?
5. For the three frozen L2 Recurrent PPO checkpoints, what happens to terminal wealth if the recurrent state is cleared at each Sunday at inference time?

### Scope and contributions

Completed and saved:

- The Gymnasium environment, observation builders, fixed scenario splits, metrics, threshold and hindsight policies, and the Bayesian filter with heuristic B1.
- Curriculum training for the three L1 candidates and direct training for the three L2 candidates.
- A sequential validation search on seed 42, then a freeze.
- Seeds 42, 43, and 44 for every frozen candidate, with unsuccessful seeds retained.
- One held-out test: 500 L1 episodes and 200 L2 episodes, plus the predefined recurrent reset diagnostic.
- 325 automated tests passing at the end of that evaluation.

Not part of the completed experiment: L3, Bayesian approximate dynamic programming (B2), Optuna studies, twelve-week reported episodes, five or more training seeds, and the belief-observation ablations. Section 8 and the deferred list in the submission audit name them. They were not implemented as reported experiments.

## 2. Problem Formulation

The implementation is `turnip/env.py`, `turnip/price_generator.py`, and `turnip/obs.py`. Defaults are in `configs/env.yaml`.

### State and observation

The environment state includes the week index, the phase (0 on Sunday, 1–12 on the selling slots), bells, inventory, the current week's base and prices, the history of prices already seen, and the previous pattern that drives the next pattern. The pattern, the pattern's latent configuration, and future prices are not in the RL observation.

The agent receives a flat `float32` vector.

| `obs_mode` | L1 dimension | L2 dimension | Contents |
| --- | --- | --- | --- |
| `min` | 17 | 18 | 13-way phase, current price/base, base scale, inventory scale, cash scale; L2 adds week fraction |
| `hist` | 41 | 54 | `min` plus the 12 slot ratios seen so far and a mask; L2 also adds the previous week's 12 ratios |
| `belief` | 22 | 23 | `min` plus a 4-pattern belief and an expected future maximum, if a provider is attached |
| `pattern_known` | 21 | — | `min` plus the true pattern. L0 only |

Frozen DQN uses `hist`. Frozen PPO and Recurrent PPO use `min`. The RL agents are not given `info["privileged"]`.

### Partial observability

The pattern index and the latent draws (phase lengths, spike location, decreasing rate) are hidden. Two different patterns can produce the same price prefix. `min` does not include earlier prices in the week. `hist` includes prices already revealed. Neither includes future prices.

### Action space

`Discrete(5)`. Action `a ∈ {0,1,2,3,4}` is the fraction `a/4`.

Sunday (`phase = 0`), with base price `b` and cash `w`:

```text
n_buy = (w * a) // (4 * b)
cost = n_buy * b
```

Selling slot `s = phase - 1`, inventory `h`, price `p`:

```text
n_sell = (h * a) // 4
revenue = n_sell * p
```

Action 4 sells the entire inventory because `(h * 4) // 4 = h`. Every action is legal.

### Transition dynamics

Sunday's base is an integer drawn uniformly from 90 through 110. The 12 sell prices follow the pattern's multiplier rules and the integer ceiling `int(float32(multiplier * base) + float32(0.99999))`.

Pattern transition matrix, rows previous and columns next, patterns 0 fluctuating, 1 large spike, 2 decreasing, 3 small spike (`turnip/price_generator.py`, also section 2.3 of the implementation spec):

```text
[[0.20, 0.30, 0.15, 0.35],
 [0.50, 0.05, 0.20, 0.25],
 [0.25, 0.45, 0.05, 0.25],
 [0.45, 0.25, 0.15, 0.15]]
```

The first week of an episode draws the previous pattern from the stationary distribution. Unsold turnips are removed after Saturday afternoon. Their cost is not refunded. `auto_liquidate_last_slot` defaults to false and was not enabled for the reported runs.

### Reward and objective

Neutral mode, used for all reported training:

```text
r_t = (bells after the action - bells before the action) / B0
```

`B0 = 100000`. `gamma = 1`. External income changes bells and is not included in `r_t`. The checked identity is:

```text
(sum of rewards) * B0 = terminal wealth - B0 - income_total
```

Trading profit uses the same decomposition:

```text
trading profit = terminal wealth - initial wealth - external income
```

On L1, `income_total = 0` and one episode is one week, so trading profit equals weekly profit. On a finished L2 episode, `income_total = 15000`.

L1's reported objective is mean weekly trading profit. L2's reported primary objective is mean terminal wealth. Mean trading profit is also reported so that a no-trade wealth of 115,000 is not mistaken for a trading gain.

A logarithmic end-of-week reward exists in the environment. It was not the training objective.

### Episode termination

L1 terminates after the 13th decision, when the week ends. L2 terminates after four weeks, 52 decisions. There is no time-limit truncation separate from that termination in the reported rollouts.

### L1 and L2

| | L1 | L2 as reported |
| --- | --- | --- |
| Weeks | 1 | 4 |
| Steps | 13 | 52 |
| Income | 0 | 5,000 at the start of weeks 2, 3, and 4 |
| Primary metric | Mean weekly trading profit | Mean terminal wealth |
| Frozen RL protocol | Curriculum | Direct training |
| DQN observation | `hist`, 41 | `hist`, 54 |
| PPO observation | `min`, 17 | `min`, 18 |

The code can build longer L2 episodes. The reported test uses four weeks.

### Price-generation assumptions

The generator follows the decoded procedure named in the implementation spec (Ninji; Treeki's gist; the mcpower notes). Individual random draws are not the game's RNG. The first-purchase small-spike rule, inventory limits, and concept drift are absent. The implementation spec's section 2.6 reference table is the Gate 1 check in `turnip/reference_check.py`.

## 3. Methodology

Standard algorithm names are separate from the choices in this repository.

### Threshold policy

`turnip/baselines/threshold.py`. Buy with action 4 on Sunday. Sell with action 4 at the first slot where `price / base >= theta`. If that never happens, sell on Saturday afternoon (slot 11). The frozen and reported rule uses `theta = 2.0`. A two-threshold option exists in the class and was not the reported policy.

### Privileged full-buy Hindsight

`turnip/baselines/hindsight.py`. It reads `info["privileged"]["week_prices"]`, buys the full budget, and sells at the week's maximum (ties toward the earlier slot). It is labelled privileged in the final summaries. It is not deployable. It is not a universal optimal upper bound: it is one rule that sees the future, restricted to a full Sunday purchase and a single sell at the max.

### Bayesian inference and the heuristic selling policy

`turnip/bayes/`. The filter maintains a posterior over the generator's patterns and discrete configurations, using the public prices and the known transition matrix. It does not read privileged fields.

The selling rule is B1, documented in `turnip/bayes/policy.py`: on a selling slot, sell everything if `price >= kappa * E[maximum of strictly later slots]`. The expectation is a Monte Carlo forecast from the posterior. Saturday afternoon sells any remainder without a forecast. This is not an optimal dynamic program. The stretch policy B2 in the implementation spec was not built.

Frozen settings, checked against the validation artifacts before the test scenarios were generated:

- `kappa = 0.9`, `n_trajectories = 512`, prediction seed 0, `purchase_sizing = false`.
- L1 uses B1. One-week episodes discard the posterior in `reset`.
- L2 Bayesian A sets `propagate_across_weeks = false` (stationary prior every week).
- L2 Bayesian B sets `propagate_across_weeks = true` (pattern posterior through the transition matrix; configuration latents reset).

Sunday purchases are the full budget for these frozen references.

### Standard DQN

Stable-Baselines3 `DQN` via `turnip/agents/dqn.py`. The module states that the update is standard DQN and that Double DQN is not implemented. The frozen networks are MLPs of widths 128 and 128. The replay buffer, a target network, and ε-greedy exploration are the library mechanisms. Frozen `gamma = 1`, `train_freq = 4`, `target_update_interval = 1000`, `exploration_final_eps = 0.05`, `buffer_size = 50000`, `batch_size = 64`, `learning_starts = 1000`. One environment, CPU.

L1 learning rate is 0.0001 and `exploration_fraction` is 0.3. L2 learning rate is 0.0003 and `exploration_fraction` is 0.3. Exact dictionaries are in `results/eval/multiseed_confirmation_seeds42_43_44_20261213/frozen_configs.json`.

### Memoryless PPO

Stable-Baselines3 `PPO`, `MlpPolicy`, through `turnip/agents/ppo.py`. Frozen shared choices: `gamma = 1`, `n_steps = 128`, `batch_size = 64`, `n_epochs = 10`, `clip_range = 0.2`, `gae_lambda = 0.95`, `vf_coef = 0.5`, `max_grad_norm = 0.5`, network widths 64 and 64, learning rate 0.0003, one environment. L1 `ent_coef = 0`. L2 `ent_coef = 0.05`. Because `n_steps = 128`, a requested 200,000 steps runs for 200,064 steps, and a requested 100,000-step stage runs for 100,096 steps.

Theory says PPO is an on-policy policy-gradient method with a clipped surrogate. The implementation-specific choices are the single environment, `gamma = 1`, the entropy values above, and the `min` observation.

### Recurrent PPO

`sb3_contrib.RecurrentPPO`, `MlpLstmPolicy`, through `turnip/agents/ppo_recurrent.py`. The frozen policy uses one LSTM layer, hidden size 64, `shared_lstm = false`, and `enable_critic_lstm = true`, so the actor and critic have separate LSTMs. Entropy is 0 on both levels. Other PPO hyperparameters match the memoryless frozen defaults, including learning rate 0.0003.

Evaluation calls `predict_current_policy` on the loaded weights. `load_recurrent_ppo` removes a pickled `predict` override if one is present. The LSTM state is cleared at `reset`, which the rollout calls at the start of each episode. Within an episode the state is kept, including across L2 week boundaries. That carry is the primary recurrent result.

The library default hidden size is larger; 64 is an explicit override. The L2 recurrent candidate is not the entropy-0.05 run. That run never bought and was excluded before the test.

### Curriculum learning

L1 candidates train in two stages. The first stage may only sell (`turnip/selling_only.py` and `turnip/agents/curriculum.py`). The second stage is unrestricted. Requested length is 100,000 steps per stage.

- DQN: `DQN.load` restores the online network, the target network, and Adam. The replay buffer starts empty and is cleared again before fine-tuning. Fine-tuning calls `learn(reset_num_timesteps=True)`. The saved fine-tune counter is 100,000 steps.
- PPO: `PPO.load`, then `learn(reset_num_timesteps=False)`.
- Recurrent PPO: `load_recurrent_ppo`, then a continuation that zeros the LSTM and sets `episode_start`, then `learn(reset_num_timesteps=False)`.

L2 candidates are direct: one `learn` call, no curriculum. The preliminary validation comparison of curriculum versus direct training is a separate, earlier result. It was not repeated on the test set, and the frozen L2 policies are the direct ones (with the later L2 hyperparameter choices for DQN and PPO).

## 4. Experimental Design

### Splits

`turnip/eval_sets.py` sets split bases train 1000, validation 2000, and test 9001. The scenario seed is `split_base * 100 + n_weeks`.

| Use | Dataset | Scenario seed | Episodes | Weeks |
| --- | --- | --- | --- | --- |
| L1 validation, confirmation | `validation_L1_1w` | 200001 | 0–499 | 1 |
| L2 validation, confirmation | `validation_L2_4w` | 200004 | 0–99 | 4 |
| L1 held-out test | `test_L1_1w` | 900101 | 0–499 | 1 |
| L2 held-out test | `test_L2_4w` | 900104 | 0–199 | 4 |

The test pattern arrays differ from the train and validation arrays of the same shape. Recorded hashes are in `results/eval/final_heldout_test_l1_l2_20261213/test_scenario_metadata.json`. The internal plan's larger pools (10,000 L1 weeks and 2,000 L2 episodes) are the generator defaults. The reported test uses 500 and 200. That size was fixed before the test results were seen.

### Training budgets

| Candidate | Protocol | Requested steps | Actual counter used in confirmation |
| --- | --- | --- | --- |
| L1 DQN | Curriculum | 100,000 + 100,000 | Fine-tune counter 100,000 |
| L1 PPO and Recurrent PPO | Curriculum | 100,000 + 100,000 | 200,192 total (`n_steps = 128`) |
| L2 DQN | Direct | 200,000 | 200,000 |
| L2 PPO and Recurrent PPO | Direct | 200,000 | 200,064 |

Device CPU, one environment, `gamma = 1`.

### Hyperparameter search

The search was sequential and manual, on seed 42, scored on the validation split. Optuna is installed and was not used to choose the frozen configurations. There is no saved Optuna study.

Tested L2 configurations, all direct training:

| Family | Values | Outcome on the validation metric | Artifact directory |
| --- | --- | --- | --- |
| PPO entropy, lr 0.0003 | 0.01, 0.05, 0.10 | 0.05 mean terminal wealth 497,155.10. The other two stay at 115,000 | `results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/` |
| PPO learning rate, entropy 0.05 | 0.0001, 0.00005, compared with 0.0003 | Both smaller rates stay at 115,000 | `results/eval/l2_ppo_lr_1e-4_5e-5_ent0p05_direct_200k_seed42_20261212/` |
| DQN learning rate, exploration 0.3 | 0.00005, 0.0003 | Means 159,984.74 and 758,405.13 | `results/eval/l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/` |
| DQN exploration, lr 0.0003 | 0.1, 0.5, compared with 0.3 | Means 753,819.09 and 709,531.70 | `results/eval/l2_dqn_explore_0p1_0p5_lr3e-4_direct_200k_seed42_20261213/` |
| Recurrent PPO entropy, lr 0.0003, LSTM 64 | 0.05, compared with historical 0 | 0.05 stays at 115,000. Historical 0 has validation mean 461,622.41 | `results/eval/l2_recurrent_ppo_ent0p05_direct_200k_seed42_20261213/` and `results/eval/l2_recurrent_ppo_direct_200k_validation_100ep_20261212/checkpoints/step_200064.json` |

The means above are `metrics.mean` or `metrics.mean_terminal_wealth` in the final checkpoint JSON of each trial. They are validation scores for seed 42.

A planned DQN target-update search was not run.

### Frozen configurations

Recorded in `results/eval/multiseed_confirmation_seeds42_43_44_20261213/frozen_configs.json` and copied into `results/eval/final_heldout_test_l1_l2_20261213/frozen_evaluation_manifest.json`.

- L1 curriculum DQN: lr 0.0001, exploration fraction 0.3, target update 1000, `hist`.
- L1 curriculum PPO: entropy 0, lr 0.0003, `min`.
- L1 curriculum Recurrent PPO: entropy 0, lr 0.0003, LSTM 64, `min`.
- L2 direct DQN: lr 0.0003, exploration fraction 0.3, target update 1000, `hist`.
- L2 direct PPO: entropy 0.05, lr 0.0003, `min`.
- L2 direct Recurrent PPO: entropy 0, lr 0.0003, LSTM 64, `min`.

Seeds 42, 43, and 44 are all retained. Final checkpoints only. No seed was removed after the test.

### Model selection rules

Selection used validation scores on seed 42, before the other seeds and before the test. The rule that was applied:

- Keep a PPO entropy or learning rate only when it was the unique tested value that purchased on that validation run.
- Keep the DQN learning rate and exploration fraction with the higher validation mean on seed 42. The exploration variants did not replace 0.3.
- Keep Recurrent PPO entropy 0. The entropy 0.05 run did not purchase.
- Then train or reuse seeds 42, 43, and 44 and report all of them. Test scores were not used to drop a seed or to change a hyperparameter.

### Statistical analysis

Held-out paired differences use `turnip.metrics.paired_episode_difference`: 2,000 bootstrap resamples of the paired episode differences, seed 9001. The interval is scenario variation for those fixed policies.

The equal-weight comparison averages the three seeds' episode outcomes on each test episode, then applies the same paired bootstrap. That interval is conditional on the three frozen policies. It is not an interval over training seeds.

Across-seed summaries are the mean, sample standard deviation with `ddof = 1`, minimum, and maximum of the three seed-level means. Seed-episode rows are not pooled as independent replications.

### Metric definitions

Within a level the definitions are the ones in `turnip/metrics.py` and the final evaluation script.

| Metric | Definition in the final test |
| --- | --- |
| Trading profit | Terminal wealth minus initial wealth minus external income |
| L1 primary | Mean weekly trading profit. Equal to mean trading profit on these one-week episodes |
| L2 primary | Mean terminal wealth |
| Median and SD | Median and sample SD (`ddof = 1`) of the primary outcome across episodes |
| Losing-episode share | Share of episodes with trading profit strictly below 0 |
| CVaR 5% | Mean of the worst `ceil(0.05 * n)` outcomes. L1 uses weekly trading profit (25 episodes). L2 uses terminal wealth (10 episodes) |
| Purchase frequency | Share of weeks with `bought > 0` |
| Purchase fraction | Mean of `spent / wealth_start` over weeks |
| Mean spoiled | Mean episode total of turnips removed at week end |

A policy that does not purchase has purchase frequency 0. On L2 its terminal wealth is 115,000 and its trading profit is 0.

## 5. Preliminary and Validation Results

All figures in this section are validation or preliminary results. They are not the held-out test.

### Initial L1 results, seed 42

`results/eval/l1_preliminary_unified_20261212/`. Mean weekly profit (`mean_profit_bells`):

| Policy | Mean profit |
| --- | --- |
| DQN direct | 63,589.94 |
| DQN curriculum | 68,061.54 |
| PPO direct | 0.00 |
| PPO curriculum | 71,974.91 |
| Recurrent PPO direct | 0.00 |
| Recurrent PPO curriculum | 84,571.24 |
| Threshold | 59,789.51 |
| Bayesian B1 | 99,348.32 |
| Hindsight, privileged | 107,268.26 |

Direct PPO and direct Recurrent PPO do not purchase in that file. Curriculum is the protocol that was frozen for L1.

### Initial L2 results, seed 42, 100 validation episodes

`results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_summary.csv`. Mean terminal wealth:

| Policy | Mean terminal wealth | Mean trading profit | Purchases |
| --- | --- | --- | --- |
| Threshold | 398,522.77 | 283,522.77 | yes |
| Bayesian A | 1,296,762.04 | 1,181,762.04 | yes |
| Bayesian B | 1,292,959.68 | 1,177,959.68 | yes |
| DQN direct (historical, before the learning-rate search) | 333,701.90 | 218,701.90 | yes |
| DQN curriculum | 349,364.85 | 234,364.85 | yes |
| PPO direct | 115,000.00 | 0 | no |
| PPO curriculum | 115,000.00 | 0 | no |
| Recurrent PPO direct, entropy 0 | 461,622.41 | 346,622.41 | yes |
| Recurrent PPO curriculum | 115,000.00 | 0 | no |
| Hindsight, privileged | 1,542,151.18 | 1,427,151.18 | yes |

The later L2 DQN candidate is the learning-rate 0.0003 run, validation mean 758,405.13, not the 333,701.90 row. The later L2 PPO candidate is entropy 0.05, validation mean 497,155.10, not the never-buy historical PPO row.

### Direct versus curriculum

On the L1 validation file, curriculum mean profit is higher than direct for all three algorithms, and the direct PPO and direct Recurrent PPO means are zero. On the L2 unified file, curriculum does not rescue PPO or Recurrent PPO: both curriculum rows are the no-trade wealth 115,000, while direct Recurrent PPO with entropy 0 reaches 461,622.41. Direct and curriculum DQN in that early file are close (333,701.90 and 349,364.85) and both purchase. Figure: `results/eval/final_heldout_test_l1_l2_20261213/figures/validation_curriculum_vs_direct.png` (and `.pdf`), titled as validation.

The frozen choice was curriculum on L1 and direct on L2. That choice was not re-tuned on the test set.

### PPO entropy, PPO learning rate, DQN learning rate, DQN exploration, Recurrent PPO entropy

The table in section 4 is the validation record. Entropy 0.01, entropy 0.10, learning rates 0.0001 and 0.00005, and recurrent entropy 0.05 finish at exactly 115,000 on those validation checkpoints. DQN exploration 0.1 and 0.5 stay below the seed-42 mean of the exploration-0.3 candidate (758,405.13 versus 753,819.09 and 709,531.70). Figure: `figures/validation_hyperparameters.png` in the final evaluation directory. Curves for the three candidates that were kept from this search, still on validation: `figures/validation_training_curves.png`.

### Bayesian purchase-sizing diagnostic

`results/eval/l2_unified_preliminary_validation_100ep_20261212/purchase_sizing_20ep.json`. The file says the 20-episode means are not comparable to the 100-episode table. On episodes 0–19, Bayesian C (the sizing variant) has Sunday action counts `[0, 0, 0, 0, 80]`, so every recorded Sunday is a full buy. The paired terminal-wealth difference of C minus B is 0, with interval [0, 0]. The final references use `purchase_sizing = false`. The diagnostic was not run again on the test set.

### Multi-seed confirmation (validation)

`results/eval/multiseed_confirmation_seeds42_43_44_20261213/aggregate_summary.json`. Eight checkpoints were reused and ten were trained. Seeds in order 42, 43, 44.

L1 mean weekly profit:

| Algorithm | Seed means | Across-seed mean | Sample SD | Seeds that purchase |
| --- | --- | --- | --- | --- |
| DQN | 68,061.54; 90,962.06; 78,487.89 | 79,170.50 | 11,465.51 | 3 |
| PPO | 71,974.91; 0; 62,197.72 | 44,724.21 | 39,039.59 | 2 |
| Recurrent PPO | 84,571.24; 89,357.52; 83,143.32 | 85,690.69 | 3,254.84 | 3 |

Validation references on the same L1 episodes: Threshold 59,789.51, Bayesian B1 99,348.32.

L2 mean terminal wealth (trading profit in the source file is wealth minus 115,000):

| Algorithm | Seed means | Across-seed mean | Sample SD | Seeds that purchase |
| --- | --- | --- | --- | --- |
| DQN | 758,405.13; 821,648.11; 922,984.42 | 834,345.89 | 83,021.15 | 3 |
| PPO | 497,155.10; 115,000; 115,000 | 242,385.03 | 220,637.35 | 1 |
| Recurrent PPO | 461,622.41; 115,000; 114,853.42 | 230,491.94 | 200,164.87 | 2 |

Validation references: Threshold 398,522.77, Bayesian A 1,296,762.04. Bayesian B's 100-episode validation mean in the unified file is 1,292,959.68. Recurrent PPO seed 44's validation trading profit is −146.58.

## 6. Final Held-Out Test Results

Authoritative directory: `results/eval/final_heldout_test_l1_l2_20261213/`.

Per-policy numbers are the `summary.json` files under `policies/`. Across-seed numbers are `tables/across_seeds.json`. Paired tests are `tables/paired_comparisons.csv` (bootstrap seed 9001, 2,000 resamples).

### L1, each policy

Primary column is mean weekly trading profit, which equals mean trading profit. Terminal wealth is 100,000 plus that profit. CVaR is on weekly trading profit. Purchase fraction for the full-buy policies is 0.99951368.

| Policy | Mean profit | Median | SD | Losing share | CVaR 5% | Purchase frequency | Spoiled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQN 42 | 66,410.65 | 40,713 | 91,449.29 | 0.168 | −45,024.04 | 1 | 0 |
| DQN 43 | 86,542.76 | 40,675 | 134,949.26 | 0.192 | −45,955.96 | 1 | 0 |
| DQN 44 | 76,351.49 | 40,648 | 106,143.46 | 0.138 | −46,732.48 | 1 | 0 |
| PPO 42 | 66,033.66 | 36,761.5 | 120,030.86 | 0.264 | −48,194.28 | 1 | 0 |
| PPO 43 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PPO 44 | 59,435.40 | 39,441 | 90,283.54 | 0.198 | −55,478.16 | 1 | 0 |
| Recurrent PPO 42 | 82,295.69 | 39,780 | 139,045.69 | 0.266 | −52,904.76 | 1 | 0 |
| Recurrent PPO 43 | 85,727.12 | 44,206 | 130,477.70 | 0.194 | −53,436.48 | 1 | 0 |
| Recurrent PPO 44 | 82,561.94 | 41,132.5 | 125,010.98 | 0.150 | −50,494.12 | 1 | 0 |
| Threshold | 48,579.08 | −27,209 | 151,846.73 | 0.570 | −68,084.16 | 1 | 0 |
| Bayesian B1 | 94,973.03 | 41,000 | 130,727.19 | 0.118 | −41,478.12 | 1 | 0 |
| Hindsight, privileged | 102,253.08 | 49,164 | 126,207.20 | 0.118 | −13,344.28 | 1 | 0 |

PPO 43 Sunday actions are `[500, 0, 0, 0, 0]`. It does not purchase. Every other L1 policy in the table has Sunday actions `[0, 0, 0, 0, 500]`.

### L2, each policy

Primary column is mean terminal wealth. Trading profit is shown beside it. CVaR is on terminal wealth. Sunday counts are out of 800.

| Policy | Terminal wealth | Trading profit | Median wealth | SD | Losing share | CVaR 5% | Purchase frequency | Purchase fraction | Spoiled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN 42 | 789,782.09 | 674,782.09 | 555,566 | 667,109.50 | 0.045 | 92,662.9 | 1 | 0.9906 | 4.60 |
| DQN 43 | 818,778.25 | 703,778.25 | 562,844.5 | 795,291.27 | 0.055 | 89,641.9 | 1 | 0.9491 | 6.89 |
| DQN 44 | 997,406.66 | 882,406.66 | 583,041.5 | 1,091,896.59 | 0.050 | 74,574.3 | 1 | 0.9944 | 37.53 |
| PPO 42 | 509,390.45 | 394,390.45 | 303,846 | 579,077.13 | 0.285 | 1,372.4 | 1 | 0.9995 | 287.35 |
| PPO 43 | 115,000 | 0 | 115,000 | 0 | 0 | 115,000 | 0 | 0 | 0 |
| PPO 44 | 115,000 | 0 | 115,000 | 0 | 0 | 115,000 | 0 | 0 | 0 |
| Recurrent PPO 42 | 456,486.96 | 341,486.96 | 435,545 | 286,548.76 | 0.110 | 59,095.4 | 1 | 0.9996 | 0 |
| Recurrent PPO 43 | 115,000 | 0 | 115,000 | 0 | 0 | 115,000 | 0 | 0 | 0 |
| Recurrent PPO 44 | 114,398.20 | −601.81 | 115,000 | 4,519.14 | 0.230 | 104,265.8 | 0.105 | 0.0262 | 6.08 |
| Threshold | 445,281.86 | 330,281.86 | 134,678 | 955,988.95 | 0.480 | 9,160 | 1 | 0.9994 | 0 |
| Bayesian A | 1,256,060.43 | 1,141,060.43 | 681,900 | 1,373,979.50 | 0.010 | 138,695.1 | 1 | 0.9997 | 0 |
| Bayesian B | 1,253,855.28 | 1,138,855.28 | 691,749 | 1,368,075.79 | 0.010 | 138,989 | 1 | 0.9997 | 0 |
| Hindsight, privileged | 1,538,700.98 | 1,423,700.98 | 1,019,271.5 | 1,483,120.29 | 0 | 249,765.1 | 1 | 0.9997 | 0 |

PPO 43, PPO 44, and Recurrent PPO 43 do not purchase (800 Sunday action-0 counts). Recurrent PPO 44 Sunday counts are `[716, 84, 0, 0, 0]`. Its mean wealth is below the no-trade level. DQN Sunday counts are `[0, 0, 11, 7, 782]`, `[0, 0, 40, 82, 678]`, and `[0, 0, 8, 1, 791]`.

### Across-seed means

From `tables/across_seeds.json`. L1 primary is weekly trading profit. L2 primary is terminal wealth. The trading-profit across-seed means on L2 are 753,655.66 (DQN), 131,463.48 (PPO), and 113,628.38 (Recurrent PPO).

| Level | Algorithm | Across-seed mean | Sample SD | Min | Max | Seeds that purchase | Seeds with positive mean trading profit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | DQN | 76,434.96 | 10,066.32 | 66,410.65 | 86,542.76 | 3 | 3 |
| L1 | PPO | 41,823.02 | 36,369.74 | 0 | 66,033.66 | 2 | 2 |
| L1 | Recurrent PPO | 83,528.25 | 1,908.93 | 82,295.69 | 85,727.12 | 3 | 3 |
| L2 | DQN | 868,655.66 | 112,440.24 | 789,782.09 | 997,406.66 | 3 | 3 |
| L2 | PPO | 246,463.48 | 227,701.43 | 115,000 | 509,390.45 | 1 | 1 |
| L2 | Recurrent PPO | 228,628.38 | 197,331.54 | 114,398.20 | 456,486.96 | 2 | 1 |

### Paired comparisons

Exact rows: `tables/paired_comparisons.csv`. A positive difference means the first policy's mean is higher. Intervals that lie entirely on one side of zero are described that way. Intervals that contain zero are described that way.

L1, trading profit, RL minus Threshold: the eight purchasing seeds have intervals entirely above zero. PPO seed 43's mean difference is −48,579.08, interval entirely below zero, and it is higher on a share 0.570 of episodes (the episodes where Threshold's profit is negative). The equal-weight DQN and Recurrent PPO intervals against Threshold lie entirely above zero (means 27,855.88 and 34,949.17). The equal-weight PPO interval against Threshold contains zero (mean −6,756.06, interval about [−15,932, 1,919]).

L1, every seed and every equal-weight row against Bayesian B1: the interval lies entirely below zero.

L2, terminal wealth, DQN minus Threshold: seed means 344,500.23, 373,496.39, and 552,124.80. All three intervals lie entirely above zero. The equal-weight mean difference is 423,373.80, and that interval also lies entirely above zero.

L2 PPO seed 42 minus Threshold: mean 64,108.59, interval about [−45,821, 156,969], which contains zero. Seeds 43 and 44 match the no-trade gap versus Threshold, mean −330,281.86, interval entirely below zero. Recurrent PPO seed 42 minus Threshold: mean 11,205.10, interval about [−130,965, 130,365], which contains zero. Seed 43 is the no-trade gap. Seed 44's mean difference is −330,883.67, interval entirely below zero.

L2, every RL seed and every equal-weight row against Bayesian A and against Bayesian B: the interval lies entirely below zero.

The equal-weight intervals are conditional on the three frozen policies of that algorithm. They are not training-seed confidence intervals.

### Bayesian cross-week memory

`tables/bayesian_memory.json`. Bayesian B minus Bayesian A on the 200 test episodes: mean terminal-wealth difference −2,205.15, 95% interval [−11,088.39, 5,874.62], higher on a share 0.05 of episodes. The trading-profit difference is the same number, because both policies face the same starting cash and the same income. The interval contains zero.

Policy summaries: Bayesian A has `prior_propagations = 0`. Bayesian B has `prior_propagations = 600` (three week-to-week updates in each of 200 episodes) and `stationary_recoveries = 0`. Figure: `figures/test_bayesian_memory.png`.

### Recurrent memory diagnostic

Primary result: the carried-state rows above. Diagnostic: `tables/recurrent_diagnostic.json`. Carried minus weekly reset, terminal wealth:

| Comparison | Mean difference | 95% interval | Share carried is higher |
| --- | --- | --- | --- |
| Seed 42 | −150,139.64 | [−204,928.82, −100,084.69] | 0.255 |
| Seed 43 | 0 | [0, 0] | 0 |
| Seed 44 | −601.81 | [−1,211.01, 39.22] | 0.140 |
| Equal-weight of the three policies | −50,247.15 | [−68,314.78, −33,514.72] | 0.270 |

Reset wealth is 606,626.59 for seed 42 and 115,000 for seeds 43 and 44. Seed 42's interval lies entirely below zero, so the carried-state evaluation has the lower mean on these episodes. Seed 44's interval contains zero. The reset evaluation cleared state 800 times (200 episodes × 4 Sundays). Figure: `figures/test_recurrent_reset_diagnostic.png`.

This is an inference-time change to three already trained models. It is not a comparison against a memoryless PPO trained separately, and it was not a candidate for selection.

### Integrity recorded with the test

Each RL `summary.json` has `weights_modified: false` and `predict_attached_after_load: false`. L2 Recurrent PPO seed 42 has `predict_shadow_before_safe_load: true`; after the safe load the override is absent and prediction uses `predict_current_policy`. L2 recurrent audits record `internal_week_boundaries = 600` and `boundaries_continued = 600`. L1 recurrent audits record 0 internal boundaries and 6,500 steps. L2 rollouts have 10,400 steps.

## 7. Supported Findings and Discussion

### L1 purchasing policies have positive mean profit, and Recurrent PPO is the tightest across seeds

Measured: the three L1 DQN means are 66,410.65, 86,542.76, and 76,351.49. The three Recurrent PPO means are 82,295.69, 85,727.12, and 82,561.94. Across-seed means are 76,434.96 (SD 10,066.32) and 83,528.25 (SD 1,908.93). All six purchase every week.

Evidence: `policies/l1_dqn_seed*/summary.json`, `policies/l1_ppo_recurrent_seed*/summary.json`, `tables/across_seeds.json`. Figure: `figures/l1_test_profit.png`, `figures/test_across_seed_mean_sd.png`.

Interpretation, measured: on this test, those six checkpoints earn a positive mean weekly trading profit, and the three recurrent means sit in a band of about 3,400 bells.

Limitation: three seeds. The small SD describes those three numbers.

### Eight of nine L1 seeds beat Threshold on the paired mean; all nine are below Bayesian B1

Measured: eight purchasing L1 seeds have Threshold intervals entirely above zero. PPO 43's interval is entirely below zero. All nine Bayesian B1 intervals are entirely below zero. Threshold's own mean is 48,579.08 and its median is −27,209.

Evidence: `tables/paired_comparisons.csv`, `policies/l1_threshold/summary.json`, `policies/l1_bayesian_b1/summary.json`.

Interpretation, measured: the paired scenario intervals separate these fixed policies on this test set. They do not by themselves rank the training algorithms as distributions over seeds.

Hypothesis, not a measurement: a larger set of training seeds would keep Recurrent PPO above DQN. The three observed recurrent means are higher than the three observed DQN means, and that is the whole sample.

### L2 DQN purchases on every seed and its Threshold intervals lie above zero

Measured: wealth 789,782.09, 818,778.25, and 997,406.66. Trading profits are those figures minus 115,000. Each paired interval against Threshold lies entirely above zero. Each interval against Bayesian A and Bayesian B lies entirely below zero. Losing shares are 0.045, 0.055, and 0.050. Mean spoiled inventory is 4.60, 6.89, and 37.53.

Evidence: `policies/l2_dqn_seed*/summary.json`, `tables/paired_comparisons.csv`. Figure: `figures/l2_test_wealth.png`, `figures/test_risk.png`.

Interpretation, measured: on these 200 episodes the three frozen DQN checkpoints finish ahead of Threshold on average and behind both Bayesian policies on average.

### L2 PPO and L2 Recurrent PPO do not purchase on every seed

Measured: PPO 43 and 44, and Recurrent PPO 43, have purchase frequency 0 and wealth exactly 115,000. PPO 42's wealth is 509,390.45 and its Threshold interval contains zero. It spoils 287.35 turnips on average and its CVaR of terminal wealth is 1,372.4. Recurrent PPO 42's wealth is 456,486.96 and its Threshold interval contains zero. Recurrent PPO 44 buys on 10.5% of weeks, trading profit −601.81, wealth 114,398.20.

Evidence: the matching `summary.json` files and `tables/across_seeds.json` (`seeds_that_purchase` 1 for PPO and 2 for Recurrent PPO; `seeds_with_positive_mean_trading_profit` 1 for both).

Interpretation, measured: for these hyperparameters and these three seeds, a purchasing L2 PPO or Recurrent PPO policy is not what every seed learns. The across-seed mean mixes purchasing and non-purchasing checkpoints.

Hypothesis, not a measurement: a different entropy schedule or a longer budget would remove the collapse. That was not tested, and the entropy values that were tested on seed 42 are already recorded. Entropy 0.05 was the only tested PPO entropy that purchased on that seed; it still failed to purchase on seeds 43 and 44.

### Bayesian B is not separated from Bayesian A on this test

Measured: mean difference −2,205.15 bells, interval containing zero, B higher on 5% of episodes, with 600 prior propagations and 0 stationary recoveries.

Evidence: `tables/bayesian_memory.json`, `policies/l2_bayesian_a/summary.json`, `policies/l2_bayesian_b/summary.json`.

Interpretation, measured: cross-week propagation ran, and the mean wealth difference on these 200 episodes is small relative to the episode SD (about 1.37 million). The interval does not place the difference entirely on one side of zero.

Hypothesis, not a measurement: propagation would help under a different kappa or a longer horizon. Those conditions were not in the frozen test.

### Clearing the L2 recurrent state at each Sunday changes seed 42

Measured: seed 42 carried wealth 456,486.96 versus reset wealth 606,626.59. The paired interval for carried minus reset lies entirely below zero. Seed 43 is identical in both conditions because neither buys. Seed 44's interval contains zero.

Evidence: `tables/recurrent_diagnostic.json` and the two seed-42 summary files.

Interpretation, measured: for this one trained checkpoint, the inference procedure that keeps state across weeks has a lower mean terminal wealth on these episodes than the procedure that resets state every Sunday.

This does not measure the value of training an LSTM. The weights were trained to carry state. The reset run changes the inference procedure only. The validation fact that direct Recurrent PPO with entropy 0 purchased, while several memoryless PPO settings did not, is a different comparison and lives in the validation files, not in this diagnostic.

### Hindsight is higher, and it sees the future

Measured: L1 mean profit 102,253.08. L2 mean wealth 1,538,700.98, losing share 0.

Evidence: `policies/l1_hindsight/summary.json`, `policies/l2_hindsight/summary.json`.

Interpretation: these are the outcomes of a privileged full-buy, sell-at-max rule. They are a reference point for that rule. They are not a deployable score and not a bound on every other trading rule.

### The test repeats the validation pattern of which seeds purchase

Measured on validation (`aggregate_summary.json`) and on the test (`across_seeds.json`): L1 PPO seed 43 does not purchase; L2 PPO seeds 43 and 44 do not purchase; L2 Recurrent PPO seed 43 does not purchase; L2 Recurrent PPO seed 44's mean wealth is below 115,000 on both splits (validation 114,853.42, test 114,398.20). L1 and L2 DQN purchase on all three seeds on both splits.

The levels of the means move between the 100-episode L2 validation slice and the 200-episode test. The purchase pattern does not.

## 8. Limitations

- Three training seeds. Across-seed SDs are sample statistics of those three means. They are not a confidence interval for retraining.
- Scenario bootstrap intervals and training-seed variability answer different questions. The report should not describe a paired episode interval as uncertainty over seeds, and it should not describe the three-seed SD as a scenario interval.
- The simulator assumes the decoded generator, a stationary transition matrix, no first-purchase rule, and no inventory limits.
- The hyperparameter search was a short sequential grid on seed 42. It did not cover the ranges in the implementation spec, and it did not use Optuna. Several tested settings never buy. That search is validation, not an independent test.
- Frozen candidates differ in observation (`hist` versus `min`), entropy, learning rate, and curriculum versus direct training. A single "DQN versus PPO" sentence that ignores those differences overclaims.
- L2 PPO no-purchase on two seeds dominates the across-seed mean. Leaving those seeds in is required. Averaging them with the purchasing seed describes the three runs; it does not describe a typical purchasing policy.
- The recurrent reset is an inference intervention. It does not train a memoryless control with the same budget and the same entropy.
- Bayesian evaluation is expensive relative to the RL rollouts: on the test, L1 B1 took 186.0 seconds, L2 A 347.3 seconds, and L2 B 323.4 seconds (`runtime.json`). The forecast uses 512 trajectories per prediction.
- Hindsight reads future prices.
- L1 CVaR is a profit figure and L2 CVaR is a wealth figure. They should not be plotted as the same unit without a label. The saved risk figure splits the levels.
- The reported test has 500 and 200 episodes, not the larger pools named in the internal plan.
- The purchase-sizing file's 20-episode means are not comparable to the 100-episode validation table. The file says so.

## 9. Contributions and Conclusion

The repository contains a checked turnip simulator, a heuristic Bayesian seller that knows the generator, and three RL algorithms trained under recorded protocols. The final comparison uses frozen checkpoints, three seeds, and one held-out split that was not used to choose those checkpoints.

On that test, the L1 curriculum policies that purchase have positive mean weekly trading profit. Recurrent PPO's three means are the highest and the closest together. One L1 PPO seed does not purchase. All nine L1 RL seeds have paired intervals against Bayesian B1 that lie entirely below zero.

On L2, all three DQN seeds purchase, their trading profits are positive, and their paired intervals against Threshold lie entirely above zero. Their intervals against both Bayesian policies lie entirely below zero. PPO and Recurrent PPO produce a purchasing policy on only some of the three seeds. The non-purchasing seeds finish at the no-trade wealth. One recurrent seed finishes slightly below it.

Carrying the Bayesian posterior across the four weeks does not separate Bayesian B from Bayesian A on this test: the paired interval contains zero. Resetting the trained L2 recurrent state every Sunday raises seed 42's mean wealth relative to the carried-state evaluation. That is an inference result for those weights.

Privileged hindsight, which sees future prices, has the highest means in both tables.

These are the findings the saved test supports. The course report and the 15-minute presentation are the remaining academic work.

## 10. Evidence and Figure Index

### Final test figures

All under `results/eval/final_heldout_test_l1_l2_20261213/figures/`, each as `.png` and `.pdf`.

| File stem | What it shows | Label |
| --- | --- | --- |
| `l1_test_profit` | L1 mean weekly trading profit, all seeds and references | Held-out test |
| `l2_test_wealth` | L2 mean terminal wealth, with the 115,000 line | Held-out test |
| `test_results_by_seed` | Primary metric against training seed | Held-out test |
| `test_across_seed_mean_sd` | Across-seed mean and sample SD | Held-out test |
| `test_risk` | Losing share and CVaR, split by level | Held-out test |
| `test_bayesian_memory` | Bayesian A versus Bayesian B | Held-out test |
| `test_recurrent_reset_diagnostic` | Carried minus weekly reset | Diagnostic, not a candidate |
| `validation_training_curves` | Seed-42 candidate learning curves | Validation |
| `validation_hyperparameters` | The sequential search | Validation |
| `validation_curriculum_vs_direct` | Early seed-42 curriculum comparison | Validation |

`figure_generation_failure.json` records a metric-key error during the first figure pass. The figures above were written afterward. Policy episode files were not recomputed for that fix.

### Where each numerical claim lives

| Topic | Artifact |
| --- | --- |
| Frozen hyperparameters and model hashes | `results/eval/final_heldout_test_l1_l2_20261213/frozen_evaluation_manifest.json` and `results/eval/multiseed_confirmation_seeds42_43_44_20261213/frozen_configs.json` |
| Test scenario names and seeds | `results/eval/final_heldout_test_l1_l2_20261213/test_scenario_metadata.json` |
| One policy's episodes | `results/eval/final_heldout_test_l1_l2_20261213/policies/<name>/episodes.csv` |
| One policy's metrics | `.../policies/<name>/summary.json` |
| Across-seed table | `.../tables/across_seeds.json` |
| Paired tests | `.../tables/paired_comparisons.csv` |
| Bayesian B versus A | `.../tables/bayesian_memory.json` |
| Recurrent reset | `.../tables/recurrent_diagnostic.json` |
| Runtimes | `.../runtime.json` |
| Confirmation validation aggregates | `results/eval/multiseed_confirmation_seeds42_43_44_20261213/aggregate_summary.json` |
| Early L1 seed-42 means | `results/eval/l1_preliminary_unified_20261212/summary_*.json` |
| Early L2 seed-42 table | `results/eval/l2_unified_preliminary_validation_100ep_20261212/unified_summary.csv` |
| PPO entropy validation means | final checkpoint JSON under `results/eval/l2_ppo_entropy_0p01_0p05_0p10_direct_200k_seed42_20261212/` |
| PPO learning-rate validation means | `results/eval/l2_ppo_lr_1e-4_5e-5_ent0p05_direct_200k_seed42_20261212/` |
| DQN learning-rate validation means | `results/eval/l2_dqn_lr_5e-5_3e-4_direct_200k_seed42_20261212/` |
| DQN exploration validation means | `results/eval/l2_dqn_explore_0p1_0p5_lr3e-4_direct_200k_seed42_20261213/` |
| Recurrent entropy 0.05 | `results/eval/l2_recurrent_ppo_ent0p05_direct_200k_seed42_20261213/` |
| Purchase-sizing diagnostic | `results/eval/l2_unified_preliminary_validation_100ep_20261212/purchase_sizing_20ep.json` |

### Sources named by the implementation spec

The implementation spec lists Ninji's reverse engineering, Treeki's `TurnipPrices::calculate()` gist, the mcpower pattern page, and a prior Bayesian/Kelly note. Those are pointers for the course report's bibliography. This source file does not add bibliographic records beyond that list.

### Model files for the 18 frozen policies

The manifest records each path and SHA-256. Reused zips include `results/models/` and the seed-42 trial directories. Newly trained zips are `results/eval/multiseed_confirmation_seeds42_43_44_20261213/slots/<slot>/model.zip`. Zip files are gitignored.
