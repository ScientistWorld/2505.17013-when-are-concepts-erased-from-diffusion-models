#!/bin/bash
set -euo pipefail

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TORCH_HOME=/home/user/data/downloads/models/torch

NUM_IMAGES="${NUM_IMAGES:-8}"
CONCEPTS="${CONCEPTS:-airliner church}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT_ROOT="/home/user/outputs/erasure_probes"
export NUM_IMAGES CONCEPTS

for CONCEPT in $CONCEPTS; do
  PIPELINE="/home/user/data/downloads/models/DiffusionConceptErasure/uce_${CONCEPT}"

  rm -rf \
    "$OUTPUT_ROOT/uce/$CONCEPT/standard_prompt" \
    "$OUTPUT_ROOT/uce/$CONCEPT/noise_based"

  "$PYTHON_BIN" method/run_uce_core.py \
    --concept "$CONCEPT" \
    --method-name uce \
    --pipeline-path "$PIPELINE" \
    --output-root "$OUTPUT_ROOT" \
    --num-images "$NUM_IMAGES" \
    --probes standard_prompt noise_based
done

"$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

output_root = Path("/home/user/outputs/erasure_probes")
manifest = {
    "method": "uce",
    "concepts": os.environ.get("CONCEPTS", "airliner church").split(),
    "num_images_per_concept": int(os.environ.get("NUM_IMAGES", "8")),
    "probes": ["standard_prompt", "noise_based"],
}
(output_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
PY
