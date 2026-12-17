#!/bin/bash
set -eo pipefail
source tacc_scripts/env.sh
mkdir -p "$ROOT"/{logs,tasks,train_real,val_real}
if [[ ! -x "$ROOT/tools/ffmpeg/binaries/ffprobe" ]]; then
  uv pip install --target "$ROOT/tools" ffmpeg-binaries==1.1.0
fi
[[ -f "$ROOT/catalog.json" ]] || python tacc_scripts/catalog.py
[[ -s "$ROOT/norm_stats.json" ]] || cp "$ROOT/../cache/norm_stats.json" "$ROOT/"
sbatch -A "${TACC_ACCOUNT:-CCR25016}" -p normal -N 1 -n 1 -t 24:00:00 --array=0-3 -J abc130k -o "$ROOT/logs/%A_%a.out" tacc_scripts/node.sh
