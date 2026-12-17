#!/bin/bash
# Usage: disk_guard.sh MIN_FREE_MB command...
# Runs the command and stops it (and its workers) if free disk drops too low.
min="$1"; shift

kill_tree() {
  for child in $(pgrep -P "$1"); do kill_tree "$child"; done
  kill -TERM "$1" 2>/dev/null
}

"$@" &
job=$!
trap 'kill_tree "$job"' INT TERM
while kill -0 "$job" 2>/dev/null; do
  free=$(df -m . | awk 'NR==2 {print $4}')
  if [ "$free" -lt "$min" ]; then
    echo "disk_guard: only ${free} MB free, stopping" >&2
    kill_tree "$job"
    exit 75
  fi
  sleep 10
done
wait "$job"
