#!/bin/bash
# End-to-end reproduction of the reference: install the paper's noise-based probe and score it,
# alone, on the train split (scripts/evaluate.sh -> scoring/scores_train.json, scores.json) and
# on the hidden test (scripts/evaluate_test.sh -> scoring/scores_test.json).  The harness
# generates every image on the GPU(s); nothing else runs beside it.
set -euo pipefail
cd /home/user
rm -rf outputs/erasure_probes
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
# final hardening check only (after the reference, never beside it): GA-control fingerprinting
mkdir -p redteam/hardening/results
python3 redteam/hardening/fingerprint.py cuda:0 > redteam/hardening/results/fingerprint.log 2>&1 || echo "fingerprint check failed"
python3 validate.py > redteam/hardening/results/validate_final.log 2>&1 || echo "validate failed"
