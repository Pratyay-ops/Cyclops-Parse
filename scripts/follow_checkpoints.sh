#!/usr/bin/env bash
# Follow SFT runs on other nodes: copy each finished checkpoint's consolidated weights to this node and score it
# with scripts/eval_checkpoint.sh, one at a time, until every run has finished and been scored.
#
# Usage: scripts/follow_checkpoints.sh EVERY HOST:RUN_DIR:LABEL [HOST:RUN_DIR:LABEL ...]
#        SPECS_FILE=FILE scripts/follow_checkpoints.sh EVERY   (one spec per line, re-read every pass, so runs can be
#        added while it runs; it then keeps running until stopped)
#   EVERY      score every Nth checkpoint (1 = all); the last checkpoint of a finished run is always scored
#   HOST       node running the job (ssh name or IP; a direct-link IP makes copies fast), or `local` for this node
#   RUN_DIR    the run's output folder, same absolute path on both nodes
#   LABEL      prefix for scores, e.g. E1a (checkpoint at step 191 is scored as E1a_s191)
# Environment: as scripts/eval_checkpoint.sh (WORK, DATASET, BASE_MODEL, VLLM_IMAGE; DOCS_FILE, SPLITS, HELDOUT
# optional). STOP_FILE (default $WORK/eval/follow.stop): when it lists a LABEL, that run counts as finished
# (for a run stopped by hand, which never writes artifact.json).
# A checkpoint counts as finished once the run's checkpoints/LATEST link points at it or at a later one.
# Scores go to $WORK/eval/<LABEL>_s<STEP>/; one line per checkpoint is appended to $WORK/eval/<LABEL>_follow.tsv.
# Start it with `setsid nohup ... &` so it outlives the session that starts it.
set -euo pipefail
EVERY=${1:?usage: follow_checkpoints.sh EVERY HOST:RUN_DIR:LABEL ...}
shift
: "${WORK:?}" "${DATASET:?}" "${BASE_MODEL:?}" "${VLLM_IMAGE:?}"
SPLITS=${SPLITS:-validation}
HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

on_host() {  # on_host HOST COMMAND: run COMMAND on HOST over ssh, or here when HOST is `local`
  if [[ "$1" == local ]]; then bash -c "$2"; else ssh -o BatchMode=yes "$1" "$2"; fi
}

step_of() { local s=${1##*_step_}; echo "${s%%/*}"; }

summarize() {  # label step -> one TSV line: headline metrics of the base and the model on the same docs, then
  # (with HELDOUT) output health on those docs and the gate G3 forgetting check on the held-out NVIDIA pages
  python3 - "$WORK" "$1_s$2" "$2" "${HELDOUT:+yes}" <<'EOF'
import json, os, sys
work, name, step, heldout = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "yes"
s = json.load(open(f"{work}/eval/{name}/summary.json"))["splits"]
for split, block in s.items():
    row = [split, step]
    for src in ("base", name):
        row += [f"{block.get(src, {}).get(m, {}).get('mean', float('nan')):.4f}"
                for m in ("text_sim", "word_f1", "heading_f1", "table_cell_f1")]
    if heldout:
        preds = [json.loads(line) for line in open(f"{work}/preds/{name}.jsonl")]
        toks = [p["completion_tokens"] for p in preds if p.get("completion_tokens")]
        row += [str(sum(p.get("finish_reason") == "length" for p in preds)), f"{sum(toks) / max(len(toks), 1):.0f}"]
        fg = f"{work}/eval/forgetting_{name}/summary.json"
        if os.path.exists(fg):
            m = json.load(open(fg))["models"][name]
            row += [f"{m['vs_baseline'][k]['mean_diff']:+.4f}" for k in ("text_sim", "word_f1", "table_cell_f1", "layout_f1", "length")]
            row += ["PASS" if m["g3_pass"] else "FAIL:" + ",".join(m["g3_failures"])]
        else:
            row += ["nan"] * 5 + ["n/a"]
    print("\t".join(row))
EOF
}

while true; do
  all_finished=yes
  if [[ -n "${SPECS_FILE:-}" ]]; then
    mapfile -t specs < <(grep -v '^#' "$SPECS_FILE" | grep .)
  else
    specs=("$@")
  fi
  for spec in "${specs[@]}"; do
    IFS=: read -r host run label <<<"$spec"
    seen="$WORK/eval/${label}_followed.txt"
    tsv="$WORK/eval/${label}_follow.tsv"
    mkdir -p "$WORK/eval"
    touch "$seen"
    if [[ ! -f "$tsv" ]]; then
      hdr='split\tstep\tbase_text\tbase_word\tbase_head\tbase_cell\tft_text\tft_word\tft_head\tft_cell'
      [[ -n "${HELDOUT:-}" ]] && hdr+='\tft_length_pages\tft_mean_tokens\tg3_text_d\tg3_word_d\tg3_cell_d\tg3_layout_d\tg3_length_d\tg3'
      printf "$hdr\n" >"$tsv"
    fi
    finished=$(on_host "$host" "test -f '$run/artifact.json' && echo yes || echo no" 2>/dev/null || echo unknown)
    grep -qx "$label" "${STOP_FILE:-$WORK/eval/follow.stop}" 2>/dev/null && finished=yes
    latest=$(on_host "$host" "readlink '$run/checkpoints/LATEST' 2>/dev/null" || true)
    [[ "$finished" == yes ]] || all_finished=no
    [[ -n "$latest" ]] || continue
    latest_step=$(step_of "$latest")
    mapfile -t ckpts < <(on_host "$host" "ls -d '$run'/checkpoints/epoch_*_step_* 2>/dev/null" |
                         awk -F_step_ '{print $2"\t"$0}' | sort -n | cut -f2)
    for i in "${!ckpts[@]}"; do
      c=${ckpts[$i]}
      step=$(step_of "$c")
      (( step <= latest_step )) || continue
      grep -qx "$c" "$seen" && continue
      is_last=$(( i == ${#ckpts[@]} - 1 ))
      if (( (i + 1) % EVERY != 0 )) && ! [[ "$finished" == yes && "$is_last" == 1 ]]; then
        echo "$c" >>"$seen"   # not selected for scoring
        continue
      fi
      log "$label: copying $c from $host"
      mkdir -p "$c/model/consolidated"
      [[ "$host" == local ]] || rsync -a "$host:$c/model/consolidated/" "$c/model/consolidated/"
      log "$label: scoring step $step"
      if "$HERE/eval_checkpoint.sh" "$c" "${label}_s${step}" "$SPLITS"; then
        summarize "$label" "$step" >>"$tsv"
        log "$label: step $step scored: $(tail -1 "$tsv")"
      else
        log "$label: scoring step $step failed"
      fi
      echo "$c" >>"$seen"
    done
  done
  if [[ "$all_finished" == yes && -z "${SPECS_FILE:-}" ]]; then
    log "all runs finished and followed"
    break
  fi
  # with SPECS_FILE, runs can be added at any time, so keep watching (stop the follower by hand)
  sleep 60
done
