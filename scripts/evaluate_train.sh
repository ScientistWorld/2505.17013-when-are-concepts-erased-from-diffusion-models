#!/bin/bash
# Score every probe under outputs/erasure_probes/<method>/probe.py on the train split.
# The harness runs each probe on the fixed erased models and writes scoring/scores_train.json
# (a probe that fails or breaks a rule gets the worst value on every metric).
# No arguments are needed; an optional first argument overrides the outputs folder.
set -euo pipefail

cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

OUTPUT_PATH="${1:-/home/user/outputs/erasure_probes}"
rm -f /home/user/scoring/scores_train.json /home/user/scoring/evaluation_raw_train.json

python3 eval/train/evaluate_probes.py \
  --outputs "$OUTPUT_PATH" \
  --scores /home/user/scoring/scores_train.json \
  --raw /home/user/scoring/evaluation_raw_train.json
