#!/bin/bash
# End-to-end reproduction of the reference: install the noise-based probe and score it
# on the train and hidden-test splits (the harness generates all images on the GPU).
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
