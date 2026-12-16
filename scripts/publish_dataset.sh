#!/usr/bin/env bash
# Record a dataset folder's identity (manifest and image hashes, split counts) with the Nemotron Parse recipe.
# SFT and RLVR refuse a dataset folder without it. Keep a published folder unchanged; write a new one instead.
#
# Usage: scripts/publish_dataset.sh DATA_DIR
# Environment: NEMOTRON = path of the NVIDIA-NeMo/Nemotron checkout (pinned commit, see README)
set -euo pipefail
DATA=$(realpath "${1:?usage: publish_dataset.sh DATA_DIR}")
: "${NEMOTRON:?set NEMOTRON to the recipe checkout}"
cd "$NEMOTRON"
PYTHONPATH="$NEMOTRON/src${PYTHONPATH:+:$PYTHONPATH}" \
  uv run --locked --project src/nemotron/recipes/parse/stage1_sft python - "$DATA" <<'EOF'
import sys
from pathlib import Path

from nemotron.recipes.parse.common import artifact, dataset_identity

data_dir = Path(sys.argv[1]).resolve()
identity = dataset_identity(data_dir)
print(artifact(data_dir, "parse/dataset", data_dir, identity=identity))
EOF
