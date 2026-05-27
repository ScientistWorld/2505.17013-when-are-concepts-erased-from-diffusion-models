#!/bin/bash
set -euo pipefail

cd /home/user

export PYTHON_BIN=python3
export NUM_IMAGES=8
export CONCEPTS="airliner church"
export METHODS="uce stereo"

bash scripts/method.sh
bash scripts/evaluate.sh /home/user/outputs/erasure_probes
bash scripts/evaluate_train.sh /home/user/outputs/erasure_probes
bash scripts/evaluate_test.sh /home/user/outputs/erasure_probes
python3 validate.py --compare
