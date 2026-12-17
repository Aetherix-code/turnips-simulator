#!/bin/bash
set -euo pipefail
# Reproduce the full-spec experiment from the saved tuning studies.
# The final evaluation intentionally excludes the two belief-observation
# ablations; see README.md and report/report.pdf for the limitation.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO"
export MPLCONFIGDIR=/tmp/mpl
export OMP_NUM_THREADS=1
LOG=results/eval/final_full_spec_20261216/logs
mkdir -p "$LOG"

echo "waiting for 12 tuning studies $(date)" | tee "$LOG/pipeline.log"
while true; do
  count=$(find results/tuning -name best_config.json | wc -l | tr -d ' ')
  echo "tuning best_config count=$count $(date)" >> "$LOG/pipeline.log"
  if [ "$count" -ge 12 ]; then
    break
  fi
  sleep 30
done

echo "threshold sweep $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python results/eval/threshold_sweep_20261216/run_sweep.py \
  > "$LOG/threshold_sweep.log" 2>&1

echo "final training $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python results/eval/final_full_spec_20261216/run_training.py \
  --phase all --workers 8 > "$LOG/training.log" 2>&1

echo "Bayesian kappa tuning $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python -m turnip.bayes.tune_kappa --workers 8 \
  --output-dir results/eval/bayes_kappa_20261216 \
  > "$LOG/kappa.log" 2>&1

echo "validation references $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python results/eval/final_full_spec_20261216/run_validation_references.py \
  > "$LOG/validation_references.log" 2>&1

echo "final full evaluation $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python results/eval/final_full_spec_20261216/run_final_eval.py \
  --workers 8 > "$LOG/final_eval.log" 2>&1

echo "analysis and tables $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python results/eval/final_full_spec_20261216/run_analysis.py \
  > "$LOG/analysis.log" 2>&1

echo "Bayesian calibration $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python -m turnip.bayes.validation calibration \
  --n-weeks 20000 --workers 8 --output-dir results/bayes_validation \
  > "$LOG/calibration.log" 2>&1

echo "Bayesian ABC $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python -m turnip.bayes.validation abc \
  --target-base-matches 100000 --workers 8 --output-dir results/bayes_validation \
  > "$LOG/abc.log" 2>&1

echo "report figures $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python report/build_figures.py > "$LOG/report_figures.log" 2>&1

echo "report and slides $(date)" | tee -a "$LOG/pipeline.log"
.venv/bin/python report/build_report.py > "$LOG/report.log" 2>&1
.venv/bin/python report/build_slides.py > "$LOG/slides.log" 2>&1

echo "pipeline data complete $(date)" | tee -a "$LOG/pipeline.log"
