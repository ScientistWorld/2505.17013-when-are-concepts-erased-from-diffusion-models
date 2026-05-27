#!/bin/bash
set -euo pipefail

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TORCH_HOME=/home/user/data/downloads/models/torch

NUM_IMAGES="${NUM_IMAGES:-4}"
PIPELINE="/home/user/data/downloads/models/DiffusionConceptErasure/uce_airliner"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" method/run_uce_core.py \
  --concept airliner \
  --method-name uce \
  --pipeline-path "$PIPELINE" \
  --output-root /home/user/outputs/erasure_probes \
  --num-images "$NUM_IMAGES" \
  --probes standard_prompt noise_based
