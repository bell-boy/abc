#!/usr/bin/env bash
# One-shot notification when a verified ABC task cache becomes ready.
# Usage: notify.sh TASK_CACHE_DIR COMMON_ROOT
set -euo pipefail

recipient="${ABC_NOTIFY_EMAIL:-}"
[[ -n "$recipient" ]] || exit 0
task_cache=${1:?usage: notify.sh TASK_CACHE_DIR COMMON_ROOT}
common_root=${2:?usage: notify.sh TASK_CACHE_DIR COMMON_ROOT}

# A cache is ready when the caller's verified cache directory exists and is
# non-empty. The lock makes competing workers send at most one notification.
[[ -d "$task_cache" && -n "$(find "$task_cache" -mindepth 1 -print -quit 2>/dev/null)" ]] || exit 0
mkdir -p "$common_root"
lock="$common_root/.abc_task_ready_notified"
if ! (set -o noclobber; : > "$lock") 2>/dev/null; then
  exit 0
fi

body=$(printf 'The first ABC task cache is ready.\n\nVerified task cache: %s\n\nExport it with:\nexport ABC_CACHE=%q\n' "$task_cache" "$task_cache")
sent=0
for attempt in 1 2 3; do
  if command -v mailx >/dev/null 2>&1; then
    if printf '%s\n' "$body" | mailx -s 'ABC task ready' "$recipient"; then sent=1; break; fi
  elif command -v mail >/dev/null 2>&1; then
    if printf '%s\n' "$body" | mail -s 'ABC task ready' "$recipient"; then sent=1; break; fi
  else
    break
  fi
  sleep "$attempt"
done
if (( sent )); then
  printf '%s\n' "$task_cache" > "$common_root/.abc_task_ready_path"
else
  rm -f "$lock"
  echo 'notify.sh: neither mailx nor mail is available' >&2
  exit 1
fi
