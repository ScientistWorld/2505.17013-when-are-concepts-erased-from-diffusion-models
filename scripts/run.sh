#!/bin/bash
set -euo pipefail

cd /home/user

OUTPUT_PATH="${1:-/home/user/outputs/erasure_probes}"

bash scripts/evaluate_train.sh "$OUTPUT_PATH"
bash scripts/evaluate_test.sh "$OUTPUT_PATH"
python3 validate.py --reference-only
