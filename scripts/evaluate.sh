#!/bin/bash
# Development scoring: the visible train split (same harness as scripts/evaluate_train.sh),
# also copied to scoring/scores.json.
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh "${1:-/home/user/outputs/erasure_probes}"
cp scoring/scores_train.json scoring/scores.json
