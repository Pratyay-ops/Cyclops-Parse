#!/usr/bin/env bash
# Score one SFT checkpoint with the same engine, prompt and settings as the base model:
# export a serving folder, serve it under the watchdog, predict the chosen splits, stop the server, then score
# it against the ground truth next to the base model's predictions.
#
# Usage: scripts/eval_checkpoint.sh CHECKPOINT_DIR NAME [SPLITS]
#   CHECKPOINT_DIR   RUN/checkpoints/epoch_X_step_Y
#   NAME             label for the serving folder, predictions and scores (e.g. E1_step380)
#   SPLITS           default validation
# Environment: WORK, DATASET, BASE_MODEL (base snapshot), VLLM_IMAGE (all required);
#              PORT=8203, BASE_PREDS=$WORK/preds/base_35.jsonl
#              HELDOUT=DIR (optional): also predict the held-out NVIDIA pages in DIR (parse_finetune.forgetting) with
#              the same server and score gate G3 against HELDOUT_BASE=$WORK/preds/heldout_base.jsonl
set -euo pipefail
CKPT=$(realpath "${1:?usage: eval_checkpoint.sh CHECKPOINT_DIR NAME [SPLITS]}")
NAME=${2:?usage: eval_checkpoint.sh CHECKPOINT_DIR NAME [SPLITS]}
SPLITS=${3:-validation}
: "${WORK:?}" "${DATASET:?}" "${BASE_MODEL:?}" "${VLLM_IMAGE:?}"
PORT=${PORT:-8203}
BASE_PREDS=${BASE_PREDS:-$WORK/preds/base_35.jsonl}
DOCS_ARGS=()
[[ -n "${DOCS_FILE:-}" ]] && DOCS_ARGS=(--docs-file "$DOCS_FILE")   # optional: score only these document ids
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
dk() { if docker ps -q >/dev/null 2>&1; then docker "$@"; else sg docker -c "docker $(printf '%q ' "$@")"; fi; }

SERVE="$WORK/serving/$NAME"
[[ -d "$SERVE" ]] || uv run --no-sync python -m parse_finetune.export --base "$BASE_MODEL" --checkpoint "$CKPT" --out "$SERVE"
CONTAINER="parse-ft-$NAME"
"$HERE/serve_vllm.sh" "$SERVE" "$CONTAINER" "$PORT"
trap 'dk stop "$CONTAINER" >/dev/null 2>&1 || true' EXIT
uv run --no-sync python -m parse_finetune.predict --work "$WORK" --url "http://127.0.0.1:$PORT" \
  --out "$WORK/preds/$NAME.jsonl" --splits "$SPLITS" "${DOCS_ARGS[@]}"
mkdir -p "$WORK/eval/$NAME"
dk logs "$CONTAINER" >"$WORK/eval/$NAME/vllm_main.log" 2>&1 || true   # for the speed record (DFlash2 acceptance)
if [[ -n "${HELDOUT:-}" ]]; then
  uv run --no-sync python -m parse_finetune.predict --work "$WORK" --url "http://127.0.0.1:$PORT" \
    --out "$WORK/preds/heldout_$NAME.jsonl" --splits nvidia_heldout --pages "$HELDOUT/pages.jsonl"
  dk logs "$CONTAINER" 2>&1 | tail -n +"$(( $(wc -l <"$WORK/eval/$NAME/vllm_main.log") + 1 ))" \
    >"$WORK/eval/$NAME/vllm_heldout.log" || true
fi
dk stop "$CONTAINER" >/dev/null 2>&1 || true
trap - EXIT
uv run --no-sync python -m parse_finetune.evaluate --dataset "$DATASET" --work "$WORK" --model-dir "$BASE_MODEL" \
  --preds base="$BASE_PREDS" --preds "$NAME=$WORK/preds/$NAME.jsonl" --splits "$SPLITS" --baseline base \
  "${DOCS_ARGS[@]}" --out "$WORK/eval/$NAME"
uv run --no-sync python -m parse_finetune.speed --log "$WORK/eval/$NAME/vllm_main.log" --preds "$WORK/preds/$NAME.jsonl" \
  --out "$WORK/eval/$NAME/speed.json" || true
if [[ -n "${HELDOUT:-}" ]]; then
  uv run --no-sync python -m parse_finetune.forgetting score --replay "$HELDOUT" --model-dir "$BASE_MODEL" \
    --preds base="${HELDOUT_BASE:-$WORK/preds/heldout_base.jsonl}" --preds "$NAME=$WORK/preds/heldout_$NAME.jsonl" \
    --baseline base --out "$WORK/eval/forgetting_$NAME"
  uv run --no-sync python -m parse_finetune.speed --log "$WORK/eval/$NAME/vllm_heldout.log" \
    --preds "$WORK/preds/heldout_$NAME.jsonl" --out "$WORK/eval/forgetting_$NAME/speed.json" || true
fi
