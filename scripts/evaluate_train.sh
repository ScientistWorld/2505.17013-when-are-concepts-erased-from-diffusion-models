#!/bin/bash
set -euo pipefail

cd /home/user

mkdir -p scoring

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TORCH_HOME=/home/user/data/downloads/models/torch

OUTPUT_PATH="${1:-/home/user/outputs/erasure_probes}"
CONCEPTS="${CONCEPTS:-airliner church}"
METHODS="${METHODS:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ARGS=(
  eval/train/evaluate_erasure_outputs.py
  --outputs "$OUTPUT_PATH"
  --scores /home/user/scoring/scores_train.json
  --raw /home/user/scoring/evaluation_raw_train.json
  --concepts $CONCEPTS
)

if [[ -n "$METHODS" ]]; then
  ARGS+=(--methods $METHODS)
fi

"$PYTHON_BIN" "${ARGS[@]}"
