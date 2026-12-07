#!/bin/bash
# Temporary red-team job (restored from git at the end of the audit).
# Job 2 (CPU): selector-matched comparison of the classifier-guided noise probe, reusing cached pools.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
restore_workspace
for r in variant_selector_resnet variant_better_cgnoise_clfsel; do
  echo "=== $r"; bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1; echo "rc=$?"
  grep -h "hidden test exit code" "redteam/$r/run.log"
done
restore_workspace
python3 redteam/common/rank.py
