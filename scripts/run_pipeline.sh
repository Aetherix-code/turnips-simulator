#!/bin/bash
set -euo pipefail
# Reproduce the whole experiment. Tuning resumes existing studies, and finished
# training runs and evaluations are skipped, so it is safe to run again.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl"
export OMP_NUM_THREADS=1
PY="${PY:-.venv/bin/python}"
WORKERS="${WORKERS:-8}"
LOG=results/final/logs
mkdir -p "$LOG"

step() {
  name="$1"; shift
  echo "$name $(date)" | tee -a "$LOG/pipeline.log"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
}

step tuning scripts/tune_all.py --workers "$WORKERS"
step selection scripts/select_configs.py --workers "$WORKERS"
step threshold_sweep scripts/threshold_sweep.py
step training scripts/train_all.py --phase all --workers "$WORKERS"
step kappa -m turnip.bayes.tune_kappa --workers "$WORKERS"
step validation_references scripts/validation_references.py
step evaluation scripts/evaluate_all.py --workers "$WORKERS"
step analysis scripts/analyze.py
echo "pipeline complete $(date)" | tee -a "$LOG/pipeline.log"
