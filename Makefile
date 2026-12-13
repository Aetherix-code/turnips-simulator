# Turnip RL. This Makefile installs the package and runs tests and baselines.
# It does not train the frozen policies. Those artifacts are under results/eval/.

PY ?= .venv/bin/python
LEVEL ?= L1
N_WEEKS ?= 1
SPLIT ?= validation
N_EPISODES ?=

.PHONY: help install install-agents test lint format reference eval-sets baselines sweep clean

help:
	@echo "make install        - create .venv and install the simulator (Phase 1)"
	@echo "make install-agents - additionally install torch / SB3 / optuna (Phase 2)"
	@echo "make test           - run the pytest suite"
	@echo "make lint           - ruff"
	@echo "make reference      - reproduce the spec's reference values (Gate 1)"
	@echo "make eval-sets      - build the test evaluation sets into results/eval/"
	@echo "make baselines LEVEL=L1 SPLIT=validation [N_EPISODES=...]"
	@echo "make sweep          - threshold grid search on the validation split"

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
	$(PY) -m turnip.eval_sets --split test  --level L2 --n-weeks 4  --n-episodes 2000
	$(PY) -m turnip.eval_sets --split test  --level L2 --n-weeks 12 --n-episodes 2000
	$(PY) -m turnip.eval_sets --split validation --level L1
	$(PY) -m turnip.eval_sets --split validation --level L2 --n-weeks 4  --n-episodes 2000

baselines:
	$(PY) -m turnip.baselines.compare --level $(LEVEL) --n-weeks $(N_WEEKS) --split $(SPLIT) \
		$(if $(N_EPISODES),--n-episodes $(N_EPISODES),)

sweep:
	$(PY) -m turnip.baselines.compare --level $(LEVEL) --n-weeks $(N_WEEKS) --split $(SPLIT) \
		--sweep $(if $(N_EPISODES),--n-episodes $(N_EPISODES),)

clean:
	rm -rf .pytest_cache .ruff_cache results/eval/*.npz
