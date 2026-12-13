# Turnip Market RL

A reinforcement-learning project on the *Animal Crossing: New Horizons* turnip market, for *Introduction to Reinforcement Learning* (Dr. Teddy Lazebnik).

The agent decides how many turnips to buy on Sunday and when to sell them from Monday through Saturday. The week's price pattern is hidden. Unsold turnips spoil after Saturday afternoon. The learned policies are compared with a threshold rule, a Bayesian filter that knows the price rules, and a privileged hindsight policy that sees future prices.

The experimental phase is complete. Training, the validation search, the three-seed confirmation, and the held-out test are saved. This repository does not need another training run to read those results.

The internal build plan is `Documents/TURNIP_RL_IMPLEMENTATION_SPEC_EN.md`. The factual source for the course report is `Documents/FINAL_REPORT_SOURCE_EN.md`. The official course guideline used for the audit is the Desktop file `final_project.pdf` (1 October 2024). An approved proposal file was not found in this repository.

## Motivation and objective

The turnip market is a short optimal-stopping problem with a hidden pattern. A simple price-threshold rule already makes money, and a seller who sees the week's future prices makes more. The project asks how close standard RL algorithms get to a Bayesian seller that knows the generator, when the RL agents do not receive the pattern or the generation rules.

Two tasks are reported:

- **L1.** One week. The primary result is mean weekly trading profit.
- **L2.** Four consecutive weeks. Wealth and the pattern transition carry across weeks. The primary result is mean terminal wealth. Trading profit is reported separately: it is terminal wealth minus the 100,000 starting cash minus 15,000 of external income.

## Market mechanics

Daisy Mae's Sunday price is an integer from 90 to 110. That price is also the base for the week's sell prices at Nook's Cranny. There are 12 selling slots, Monday morning through Saturday afternoon. The slot price is `int(float32(multiplier * base) + float32(0.99999))`.

The hidden pattern is one of four: fluctuating, large spike, constantly decreasing, or small spike. The next week's pattern depends on the previous week through a fixed transition matrix. The first week of an episode draws the previous pattern from the stationary distribution. The in-game "first purchase is a small spike" rule is not simulated. Inventory limits, fees, and sales to other players are not simulated.

The generator follows the reverse-engineered game procedure (Ninji; Treeki's `TurnipPrices::calculate()`; the mcpower pattern notes). It is a modelling assumption about that procedure, not a claim about every retail copy of the game.

## Environments

| Level | Episode | Decisions | What carries over |
| --- | --- | --- | --- |
| L0 | One week, true pattern included in the observation | 13 | Sanity observation only. Not a reported training result. |
| L1 | One week, pattern hidden | 13 | Nothing |
| L2 | Four weeks in the reported experiments | 52 | Cash, inventory spoilage at each week end, and the pattern transition |

Sunday is decision 0. Decisions 1–12 are the selling slots. `auto_liquidate_last_slot` exists and defaults to false. The reported policies do not force a Saturday sale.

Initial wealth is `B0 = 100000` bells. In L2, `B0 // 20 = 5000` bells are added at the start of weeks 2, 3, and 4 (15,000 in a finished episode). A policy that never buys therefore ends at exactly 115,000, with trading profit 0.

## Observations and actions

Observations are flat `float32` vectors. The modes are `min`, `hist`, `belief`, and `pattern_known`.

| Mode | L1 size | L2 size | Used by the frozen policies |
| --- | --- | --- | --- |
| `min` | 17 | 18 | Memoryless PPO and Recurrent PPO |
| `hist` | 41 | 54 | DQN |
| `belief` | 22 | 23 | Available to a belief provider. Not used by the frozen RL policies. |
| `pattern_known` | 21 | — | L0 only |

`min` contains the 13-way phase, the current price ratio, the base, inventory, and cash. L2 adds the week fraction. `hist` adds the prices already seen in the week and, on L2, the previous week. The same `min` observation is used for both PPO variants so that a recurrent network is the architectural difference. The frozen L2 comparison is not a clean memory comparison: the two PPO variants also use different entropy coefficients, and DQN uses a different observation and a curriculum on L1 only.

The action space is `Discrete(5)`. Action `a` means the fraction `a/4`:

- Sunday: buy `floor(bells * a / (4 * base))` turnips.
- A selling slot: sell `floor(held * a / 4)` turnips. Action 4 sells the whole inventory.

Every action is legal. Selling with an empty inventory does nothing.

## Reward

The reported training uses `risk_mode=neutral` and `gamma=1`. The step reward is the change in bells divided by `B0`. Buying is negative and selling is positive. External income is added to cash and is not a reward. The return identity is:

`sum of rewards * B0 = terminal wealth - B0 - income`

A `log` reward mode exists in the environment and was not the training objective.

## Algorithms and reference policies

Implemented and used in the final comparison:

- **Threshold.** Buy the full budget on Sunday. Sell everything at the first slot where `price / base >= 2.0`, otherwise on Saturday afternoon.
- **Bayesian B1.** A filter over the generator's patterns and configurations. It sells everything when the current price is at least `kappa * E[later maximum]`, with `kappa=0.9` and 512 predictive trajectories. This is a heuristic. It is not a dynamic-programming solution and it is not claimed to be optimal. On L1 the reported policy is B1. On L2, Bayesian A resets to the stationary prior each week, and Bayesian B carries the pattern posterior across weeks. Both buy the full budget. A purchase-sizing diagnostic was run earlier and was not repeated on the test set.
- **DQN.** Stable-Baselines3 `DQN`: replay buffer, target network, and ε-greedy exploration. This is standard DQN, not Double DQN.
- **Memoryless PPO.** Stable-Baselines3 `PPO` with an MLP policy.
- **Recurrent PPO.** `sb3_contrib.RecurrentPPO` with separate actor and critic LSTMs of hidden size 64.
- **Hindsight.** Buys the full budget and sells at the maximum of the week's future prices, which it reads from `info["privileged"]`. It is a privileged reference. It is not a deployable policy and it is not a universal optimal upper bound.

Random and fixed-slot baselines are implemented for the simulator checks. They are not part of the frozen final comparison.

## What was run

**Curriculum, L1 candidates.** Sell-only training for 100,000 steps, then unrestricted fine-tuning for another 100,000. DQN, PPO, and Recurrent PPO each have this protocol. PPO step counts land on 100,096 per stage because `n_steps=128`.

**Direct training, L2 candidates.** One learning call, one environment, CPU, `gamma=1`, about 200,000 steps.

**Validation search, seed 42 only.** A short sequential search, not an Optuna study:

- L2 PPO entropy `0.01`, `0.05`, and `0.10`, then learning rates `0.0001` and `0.00005` at entropy `0.05`.
- L2 DQN learning rates `0.00005` and `0.0003`, then exploration fractions `0.1` and `0.5` at learning rate `0.0003`.
- One L2 Recurrent PPO run with entropy `0.05`. It did not purchase and is not a candidate. The frozen recurrent policy keeps entropy `0`.

**Confirmation.** Seeds 42, 43, and 44 for all six frozen configurations. Eight existing checkpoints were reused and ten missing ones were trained. No seed was dropped. Directory: `results/eval/multiseed_confirmation_seeds42_43_44_20261213/`.

**Held-out test.** After the manifest was frozen: 500 L1 episodes (`test_L1_1w`, scenario seed 900101) and 200 L2 episodes (`test_L2_4w`, scenario seed 900104). Deterministic actions. Directory: `results/eval/final_heldout_test_l1_l2_20261213/`.

## Main held-out results

These numbers are from `results/eval/final_heldout_test_l1_l2_20261213/tables/across_seeds.json` and the reference summaries in `policies/`. They are across-seed means of the three seed-level means (sample SD in parentheses). L1 is mean weekly trading profit. L2 is mean terminal wealth.

| Policy | L1 profit | L2 terminal wealth |
| --- | --- | --- |
| DQN | 76,434.96 (10,066.32) | 868,655.66 (112,440.24) |
| PPO | 41,823.02 (36,369.74) | 246,463.48 (227,701.43) |
| Recurrent PPO | 83,528.25 (1,908.93) | 228,628.38 (197,331.54) |
| Threshold | 48,579.08 | 445,281.86 |
| Bayesian | B1: 94,973.03 | A: 1,256,060.43; B: 1,253,855.28 |
| Hindsight (privileged) | 102,253.08 | 1,538,700.98 |

L1 PPO seed 43 does not purchase. L2 PPO seeds 43 and 44 do not purchase. L2 Recurrent PPO seed 43 does not purchase, and seed 44's mean wealth is 114,398, below the 115,000 no-trade wealth. Every RL paired interval against the Bayesian reference on the test set lies entirely below zero. The three L2 DQN seeds each have a paired interval against Threshold that lies entirely above zero. Details, risk metrics, and the memory diagnostic are in `Documents/FINAL_REPORT_SOURCE_EN.md`.

## Installation

The tested interpreter is Python 3.12.4. The package requires Python ≥ 3.10. On this Windows machine the project virtual environment is `.venv`.

Simulator and tests:

```text
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Agents, matching the versions that produced the saved results:

```text
.\.venv\Scripts\python.exe -m pip install -e ".[dev,agents]"
```

Pinned versions: `numpy==2.5.5`, `gymnasium==1.4.0`, `pandas==3.1.2`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pyyaml==6.0.4`, `pytest==9.2.0`, `ruff==0.17.6`, `torch==2.15.0`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`, `optuna==5.1.0`, `tensorboard==2.22.0`.

The `Makefile` uses `.venv/bin/python`, which is the Unix path. On Windows, call the interpreter above. `make test`, `make reference`, `make baselines`, and `make sweep` do not train the frozen policies. `make eval-sets` writes cached evaluation pools; it is not the 500- and 200-episode held-out test.

## Tests

```text
.\.venv\Scripts\python.exe -m pytest --override-ini="addopts=" -q --tb=line
```

The suite that accompanied the finished evaluation reported 325 passed tests. The default `pytest` addopts are `-q`.

Gate 1, the long reference check against the generator:

```text
.\.venv\Scripts\python.exe -m turnip.reference_check
```

## Reproducing results and reading saved artifacts

**Read the results. These commands do not train.**

The held-out tables and figures are already on disk. Open:

- `results/eval/final_heldout_test_l1_l2_20261213/tables/`
- `results/eval/final_heldout_test_l1_l2_20261213/figures/`
- `results/eval/final_heldout_test_l1_l2_20261213/policies/`

To re-score the saved checkpoints without learning:

```text
.\.venv\Scripts\python.exe -u results\eval\final_heldout_test_l1_l2_20261213\run_heldout.py
```

That script does not call `model.learn()`. If `frozen_evaluation_manifest.json` already exists, it is not rewritten. If a policy directory already contains `episodes.csv` and `summary.json`, that policy is not evaluated again. If `evaluation_failure.json` is present, the script stops. `figure_generation_failure.json` is the record of a plotting error that was fixed without rerunning the policies; leave it in place.

**Do not run these if the goal is to read the finished experiment.** They train models.

- `results/eval/multiseed_confirmation_seeds42_43_44_20261213/run_confirmation.py` trains any missing seed. Completed slots are skipped, but a missing slot would be trained.
- The scripts under the hyperparameter directories in `results/eval/l2_*` call learning. They were the validation search.
- `results/smoke/` contains short smoke runs, including one recurrent run that failed and was kept.

Validation scenario seeds are 200001 (L1) and 200004 (L2). Test scenario seeds are 900101 and 900104. Training seeds for the frozen policies are 42, 43, and 44. The paired bootstrap in the final test uses 2,000 resamples and seed 9001.

Model zip files are gitignored. The final checkpoint paths and SHA-256 hashes are in `results/eval/final_heldout_test_l1_l2_20261213/frozen_evaluation_manifest.json`. Reused L1 checkpoints also live under `results/models/`. Newly trained confirmation checkpoints live under `results/eval/multiseed_confirmation_seeds42_43_44_20261213/slots/`.

## Known limitations

Three training seeds. The across-seed standard deviation describes those three numbers. The bootstrap intervals describe scenario variation for fixed policies.

The hyperparameter search was a small sequential validation search on seed 42. It was not an Optuna sweep, and several planned ablations were not run. Those deferred items are listed in `Documents/FINAL_REPORT_SOURCE_EN.md`.

Several L2 PPO and Recurrent PPO seeds never buy. L1 and L2 candidates also differ in observation, entropy coefficient, and curriculum versus direct training, so an algorithm ranking across levels is not a single controlled comparison.

Hindsight sees future prices. The Bayesian policy is a heuristic with a known generator. Resetting a trained recurrent state at each Sunday is an inference-time diagnostic, not a separately trained memoryless policy.

## Repository layout

```text
turnips-simulator/
├── configs/env.yaml          # environment defaults
├── turnip/                   # simulator, baselines, Bayesian filter, RL agents
├── tests/                    # pytest
├── results/eval/             # validation experiments and the final test
├── results/models/           # reused checkpoints (gitignored zips)
├── results/smoke/            # smoke runs, including a preserved failure
└── Documents/                # implementation spec and report source
```

`turnip/agents/` contains DQN, PPO, Recurrent PPO, curriculum transfer, and the trial runner. `turnip/bayes/` contains the filter and the heuristic policy. Importing `turnip` or `turnip.agents` does not import torch.
