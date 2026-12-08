#!/bin/bash
# Hardening check job (round 3): runs the reference, variants, baselines and shortcut probes
# through the gym's sandboxed train/test harness and summarises them in redteam/hardening/results/.
# Also writes scoring/scores_test.json, scoring/scores_train.json and scoring/scores.json from
# the reference alone.  (The standing end-to-end reproduction is scripts/reproduce.sh.)
set -euo pipefail
cd /home/user
bash redteam/hardening/run_hardening.sh
