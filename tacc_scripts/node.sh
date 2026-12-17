#!/bin/bash
set -eo pipefail
source tacc_scripts/env.sh
export TMPDIR="$ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
pids=()
for lane in 0 1 2 3; do
  python tacc_scripts/worker.py "$((4 * SLURM_ARRAY_TASK_ID + lane))" >"$ROOT/logs/$SLURM_JOB_ID-$lane.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
