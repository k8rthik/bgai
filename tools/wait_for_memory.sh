#!/usr/bin/env bash
# Block until the box has at least MIN_GB of available memory (Linux /proc/meminfo).
#
#   tools/wait_for_memory.sh MIN_GB [poll_secs=120] [max_wait_secs=0 (forever)]
#
# The Sparks are shared and GB10 GPU memory is the system RAM: a dataset_build
# part (~10.5 GB) started next to another user's GPU job took spark03 to 0 GB
# available on 2026-10-31 and it stopped answering ssh. Put this in front of
# anything memory-heavy. Exits 1 if max_wait_secs passes first.
set -euo pipefail
min_gb="${1:?MIN_GB}"; poll="${2:-120}"; max_wait="${3:-0}"
start=$(date +%s)
while :; do
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  avail_gb=$(( avail_kb / 1024 / 1024 ))
  if [ "$avail_gb" -ge "$min_gb" ]; then
    echo "[wait_for_memory] ${avail_gb} GB available >= ${min_gb} GB"
    exit 0
  fi
  if [ "$max_wait" -gt 0 ] && [ $(( $(date +%s) - start )) -ge "$max_wait" ]; then
    echo "[wait_for_memory] gave up: ${avail_gb} GB available < ${min_gb} GB after ${max_wait}s" >&2
    exit 1
  fi
  echo "[wait_for_memory] ${avail_gb} GB available < ${min_gb} GB; waiting ${poll}s"
  sleep "$poll"
done
