# Turnip RL. This Makefile installs the package, runs tests/reference checks,
# trains or tunes one policy, and runs the experiment pipeline.

PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 1
export MPLCONFIGDIR ?= /tmp/mpl
LEVEL ?= L1
N_WEEKS ?= 1
SPLIT ?= validation
N_EPISODES ?=
ALGO ?= ppo
SEED ?= 42
N_TRIALS ?= 50
WORKERS ?= 8
TRIAL_STEPS ?=
HYPERPARAMS ?= results/tuning/$(LEVEL)/$(ALGO)/best_config.json

.PHONY: help install install-agents test lint format reference eval-sets baselines sweep kappa train tune evaluate pipeline clean

help:
	@echo "make install        - create .venv and install the simulator (Phase 1)"
	@echo "make install-agents - additionally install torch / SB3 / optuna (Phase 2)"
	@echo "make test           - run the pytest suite"
	@echo "make lint           - ruff"
	@echo "make reference      - reproduce the spec's reference values (Gate 1)"
	@echo "make eval-sets      - build the test evaluation sets into results/eval/"
	@echo "make baselines LEVEL=L1 SPLIT=validation [N_EPISODES=...]"
	@echo "make sweep          - threshold grid search on the validation split"
	@echo "make kappa          - tune the Bayesian B1 kappa on validation"
	@echo "make train ALGO=ppo LEVEL=L1 SEED=42 - train one policy (Uses the tuned config)"
	@echo "make tune ALGO=ppo LEVEL=L1 N_TRIALS=50 - run the Optuna search"
	@echo "make evaluate       - evaluate the frozen full-test policies in parallel"
	@echo "make pipeline       - tune, train, evaluate and analyse everything (hours)"

install:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

install-agents:
	uv pip install --python $(PY) -e ".[dev,agents]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format .

reference:
	$(PY) -m turnip.reference_check

eval-sets:
	$(PY) -m turnip.eval_sets --split test  --level L1
	$(PY) -m turnip.eval_sets --split test  --level L0 --n-weeks 1
	$(PY) -m turnip.eval_sets --split test  --level L2 --n-weeks 4  --n-episodes 2000
	$(PY) -m turnip.eval_sets --split test  --level L2 --n-weeks 12 --n-episodes 2000
	$(PY) -m turnip.eval_sets --split validation --level L1
	$(PY) -m turnip.eval_sets --split validation --level L2 --n-weeks 4  --n-episodes 2000
	$(PY) -m turnip.eval_sets --split validation --level L2 --n-weeks 12 --n-episodes 2000

baselines:
	$(PY) -m turnip.baselines.compare --level $(LEVEL) --n-weeks $(N_WEEKS) --split $(SPLIT) \
		$(if $(N_EPISODES),--n-episodes $(N_EPISODES),)

sweep:
	$(PY) scripts/threshold_sweep.py

kappa:
	$(PY) -m turnip.bayes.tune_kappa --workers $(WORKERS) \
		--output-dir results/bayes_kappa

train:
	@test -f "$(HYPERPARAMS)" || (echo "Missing $(HYPERPARAMS); run 'make tune ALGO=$(ALGO) LEVEL=$(LEVEL)' first or pass HYPERPARAMS=..."; exit 1)
	$(PY) -m turnip.train --algorithm $(ALGO) --level $(LEVEL) --seed $(SEED) \
		--hyperparams $(HYPERPARAMS) \
		--output-dir results/train/manual/$(LEVEL)/$(ALGO)/seed$(SEED)

tune:
	$(PY) -m turnip.tune --algorithm $(ALGO) --level $(LEVEL) --n-trials $(N_TRIALS) \
		$(if $(TRIAL_STEPS),--trial-steps $(TRIAL_STEPS),) \
		--output-dir results/tuning/$(LEVEL)/$(ALGO)

evaluate:
	$(PY) scripts/evaluate_all.py --workers $(WORKERS)

pipeline:
	bash scripts/run_pipeline.sh

clean:
	rm -rf .pytest_cache .ruff_cache results/eval/*.npz
