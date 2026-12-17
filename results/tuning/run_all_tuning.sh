#!/bin/bash
# Reproduce the 12 Optuna studies used by the report.
# Each study refuses to overwrite an existing study directory.
set -u
cd /Users/dalit/Developer/turnips-simulator
export MPLCONFIGDIR=/tmp/mpl
export OMP_NUM_THREADS=1
mkdir -p results/tuning/logs

run_one() {
  algorithm="$1"; level="$2"; steps="$3"; n_validation="$4"
  echo "START $algorithm $level steps=$steps nval=$n_validation $(date)"
  .venv/bin/python -m turnip.tune \
    --algorithm "$algorithm" --level "$level" --n-trials 50 \
    --trial-steps "$steps" --n-validation "$n_validation" \
    --training-seed 42 --seed 42 \
    --output-dir "results/tuning/$level/$algorithm" \
    > "results/tuning/logs/${algorithm}_${level}.log" 2>&1
  echo "DONE $algorithm $level rc=$? $(date)"
}
export -f run_one

cat <<'LIST' | xargs -P 8 -n 4 bash -c 'run_one "$0" "$1" "$2" "$3"'
dqn L0 100000 500
dqn L1 100000 500
dqn L2_4 100000 100
dqn L2_12 100000 100
ppo L0 100000 500
ppo L1 100000 500
ppo L2_4 100000 100
ppo L2_12 100000 100
ppo_recurrent L0 20000 500
ppo_recurrent L1 20000 500
ppo_recurrent L2_4 50000 100
ppo_recurrent L2_12 50000 100
LIST
