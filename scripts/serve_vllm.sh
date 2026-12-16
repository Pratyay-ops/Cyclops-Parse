#!/usr/bin/env bash
# Serve a Nemotron 3.5 Parse model folder with vLLM in Docker, guarded by scripts/gpu_watchdog.py.
#
# Usage: scripts/serve_vllm.sh MODEL_DIR [NAME] [PORT]
#   MODEL_DIR   a local model folder: a Hugging Face snapshot (.../hub/models--.../snapshots/<rev>) or a
#               fine-tuned serving folder. Mounted read-only.
#   NAME        container name (default parse-ft-vllm)
#   PORT        host port on 127.0.0.1 (default 8201)
# Environment:
#   VLLM_IMAGE (required)          a vLLM image with native Nemotron Parse support
#   WORK (required)                work folder for the vLLM cache and logs
#   GPU_MEMORY_UTILIZATION=0.10    share of total memory vLLM takes (unified memory: of system RAM)
#   MAX_NUM_SEQS=8  SPEC_TOKENS=32 (DFlash2 draft tokens; 0 = off)  MAX_MODEL_LEN=16384
#   REP_GUARD=1                    load vllm_ext/rep_guard.py (NVIDIA's repetition-stop rule for this vLLM's V2
#                                  logits-processor interface): when a 1-5-token n-gram repeats more than REP_GUARD_MAX
#                                  (default 30) times in a row, the next token must be a coordinate, closing the block
#   WATCHDOG_WARN_GIB=20  WATCHDOG_KILL_GIB=12
# Stop with: docker stop NAME (the watchdog exits when the container is gone).
set -euo pipefail

MODEL_DIR=$(realpath "${1:?usage: serve_vllm.sh MODEL_DIR [NAME] [PORT]}")
NAME=${2:-parse-ft-vllm}
PORT=${3:-8201}
: "${VLLM_IMAGE:?set VLLM_IMAGE}"
: "${WORK:?set WORK}"
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.10}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
SPEC_TOKENS=${SPEC_TOKENS:-32}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
WARN_GIB=${WATCHDOG_WARN_GIB:-20}
KILL_GIB=${WATCHDOG_KILL_GIB:-12}
HERE=$(cd "$(dirname "$0")" && pwd)

dk() { if docker ps -q >/dev/null 2>&1; then docker "$@"; else sg docker -c "docker $(printf '%q ' "$@")"; fi; }

# Preflight: vLLM reserves its share of total memory at start; keep the watchdog floor free on top of it.
read -r total_kb avail_kb < <(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{print t, a}' /proc/meminfo)
need_gib=$(awk -v t="$total_kb" -v u="$GPU_MEMORY_UTILIZATION" -v k="$KILL_GIB" 'BEGIN{printf "%.1f", t*u/1048576 + k}')
avail_gib=$(awk -v a="$avail_kb" 'BEGIN{printf "%.1f", a/1048576}')
if awk -v a="$avail_gib" -v n="$need_gib" 'BEGIN{exit !(a < n)}'; then
  echo "refusing to start: ${avail_gib} GiB available, need ${need_gib} GiB (vLLM share + ${KILL_GIB} GiB floor)" >&2
  exit 2
fi

# A Hugging Face snapshot holds symlinks into ../../blobs, so mount the cache root and point inside it.
if [[ "$MODEL_DIR" == */hub/models--*/snapshots/* ]]; then
  MOUNT_ROOT=${MODEL_DIR%%/hub/models--*}
  INNER=/m${MODEL_DIR#"$MOUNT_ROOT"}
else
  MOUNT_ROOT=$MODEL_DIR
  INNER=/m
fi
SPEC_ARGS=()
if [[ "$SPEC_TOKENS" -gt 0 && -d "$MODEL_DIR/dflash2" ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$INNER/dflash2\",\"num_speculative_tokens\":$SPEC_TOKENS}")
fi

GUARD_ENV=() GUARD_ARGS=()
if [[ "${REP_GUARD:-0}" == 1 ]]; then
  GUARD_ENV=(-v "$(cd "$HERE/../vllm_ext" && pwd):/ext:ro" -e PYTHONPATH=/ext -e "REP_GUARD_MAX=${REP_GUARD_MAX:-30}")
  GUARD_ARGS=(--logits-processors rep_guard:RepetitionGuard)
fi

mkdir -p "$WORK/vllm-cache" "$WORK/logs"
dk rm -f "$NAME" >/dev/null 2>&1 || true
dk run -d --name "$NAME" --gpus all --ipc host --shm-size 8g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=parse \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules \
  -e VLLM_CACHE_ROOT=/vllm-cache -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -e TRITON_CACHE_DIR=/tmp/triton \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 "${GUARD_ENV[@]}" \
  -v "$MOUNT_ROOT:/m:ro" -v "$WORK/vllm-cache:/vllm-cache" \
  -p "127.0.0.1:$PORT:8000" \
  "$VLLM_IMAGE" "$INNER" \
  --served-model-name parse --trust-remote-code --dtype bfloat16 \
  --host 0.0.0.0 --port 8000 --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  "${SPEC_ARGS[@]}" "${GUARD_ARGS[@]}" >/dev/null

setsid nohup python3 "$HERE/gpu_watchdog.py" --container "$NAME" \
  --warn-below-gib "$WARN_GIB" --kill-below-gib "$KILL_GIB" \
  --log "$WORK/logs/watchdog_$NAME.log" --status-file "$WORK/logs/watchdog_$NAME.json" \
  >/dev/null 2>&1 < /dev/null &
echo $! > "$WORK/logs/watchdog_$NAME.pid"
echo "started $NAME on 127.0.0.1:$PORT (model $INNER); watchdog pid $(cat "$WORK/logs/watchdog_$NAME.pid")"

for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ready: http://127.0.0.1:$PORT"
    exit 0
  fi
  if [[ "$(dk inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]]; then
    echo "container $NAME exited; last log lines:" >&2
    dk logs --tail 40 "$NAME" >&2 || true
    exit 1
  fi
  sleep 5
done
echo "timed out waiting for $NAME to become healthy" >&2
exit 1
