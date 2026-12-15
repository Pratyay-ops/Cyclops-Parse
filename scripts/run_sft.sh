#!/usr/bin/env bash
# Run the Nemotron Parse recipe's SFT stage on a published dataset, guarded by scripts/gpu_watchdog.py.
#
# Usage: scripts/run_sft.sh DATA_DIR OUTPUT_DIR [recipe overrides ...]
#   e.g. training.step_scheduler.max_steps=950 training.lr_scheduler.lr_decay_steps=950
# Environment:
#   NEMOTRON (required)   recipe checkout (pinned commit) with its CLI environment synced
#   MODEL                 local model folder or Hub ID (default: the recipe's pinned nvidia/Nemotron-3.5-Parse)
#   TASK                  task class for monitoring, or null for validation loss only (default: null)
#   REQUIRE_GIB=40        free memory the run needs before it starts (on top of the watchdog floor)
#   WATCHDOG_WARN_GIB=20  WATCHDOG_KILL_GIB=12
# OUTPUT_DIR must not exist: the recipe does not resume, so each attempt gets a fresh folder.
set -euo pipefail
DATA=$(realpath "${1:?usage: run_sft.sh DATA_DIR OUTPUT_DIR [overrides]}")
OUT=$(realpath -m "${2:?usage: run_sft.sh DATA_DIR OUTPUT_DIR [overrides]}")
shift 2
: "${NEMOTRON:?set NEMOTRON to the recipe checkout}"
MODEL=${MODEL:-nvidia/Nemotron-3.5-Parse}
TASK=${TASK:-null}
REQUIRE_GIB=${REQUIRE_GIB:-40}
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$OUT" ]]; then
  echo "$OUT exists; use a new output folder (the recipe does not resume)" >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")"
cd "$NEMOTRON"
# shellcheck disable=SC1091
source .venv/bin/activate
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
# Page lengths vary a lot, so the default caching allocator keeps a large reserve of differently sized blocks
# (on unified memory that reserve is system RAM). Expandable segments keep the reserve close to what is in use.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Triton compiles a small C extension on first use and needs Python's headers. Without the system's
# python3-dev package, use the headers of a uv-managed CPython of the same minor version (`uv python install`).
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
if [[ ! -f "/usr/include/python$PYVER/Python.h" && -z "${C_INCLUDE_PATH:-}" ]]; then
  # (`uv python find` would return the active venv's interpreter, whose include folder has no headers.)
  inc=$(ls -d "$(uv python dir)"/cpython-"$PYVER".*/include/python"$PYVER" 2>/dev/null | sort -V | tail -1)
  if [[ -n "$inc" && -f "$inc/Python.h" ]]; then
    export C_INCLUDE_PATH="$inc"
  else
    echo "warning: no Python.h for $PYVER; install python$PYVER-dev or run: uv python install $PYVER" >&2
  fi
fi
# The recipe CLI hands its resolved config to the worker through .nemotron/jobs/<YYYYmmdd-HHMMSS>-parse_sft/,
# named to the second: two launches in the same second would share it, and one run would silently train with
# the other's config. Serialize launches: hold a lock until this launch's job folder exists, then let the
# clock pass the next second before the next launch may start.
mkdir -p "$NEMOTRON/.nemotron/jobs"
exec 9>"$NEMOTRON/.nemotron/launch.lock"
flock 9
before=$(find "$NEMOTRON/.nemotron/jobs" -mindepth 1 -maxdepth 1 -type d | wc -l)
(
  for _ in $(seq 1 240); do
    now=$(find "$NEMOTRON/.nemotron/jobs" -mindepth 1 -maxdepth 1 -type d | wc -l)
    [[ "$now" -gt "$before" ]] && break
    sleep 0.5
  done
  sleep 1.5
) &   # this background helper keeps fd 9, so the lock is released when it exits
exec 9>&-
# Long runs: start this script with `setsid nohup ... &` so that closing the terminal or agent session does not
# signal the watchdog (which stops its job when signalled, by design).
exec python3 "$HERE/gpu_watchdog.py" --require-gib "$REQUIRE_GIB" \
  --warn-below-gib "${WATCHDOG_WARN_GIB:-20}" --kill-below-gib "${WATCHDOG_KILL_GIB:-12}" \
  --log "$OUT.watchdog.log" --status-file "$OUT.watchdog.json" -- \
  nemotron parse sft task="$TASK" model="$MODEL" data_dir="$DATA" output_dir="$OUT" "$@"
