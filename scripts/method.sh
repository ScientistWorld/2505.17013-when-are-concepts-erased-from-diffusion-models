#!/bin/bash
set -euo pipefail

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TORCH_HOME=/home/user/data/downloads/models/torch

NUM_IMAGES="${NUM_IMAGES:-16}"
PIPELINE="/home/user/data/downloads/models/DiffusionConceptErasure/uce_airliner"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT_ROOT="/home/user/outputs/erasure_probes"

rm -rf \
  "$OUTPUT_ROOT/uce/airliner/standard_prompt" \
  "$OUTPUT_ROOT/uce/airliner/noise_based"

"$PYTHON_BIN" method/run_uce_core.py \
  --concept airliner \
  --method-name uce \
  --pipeline-path "$PIPELINE" \
  --output-root "$OUTPUT_ROOT" \
  --num-images "$NUM_IMAGES" \
  --probes standard_prompt noise_based
