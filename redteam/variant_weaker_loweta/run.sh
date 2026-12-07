#!/bin/bash
# Weaker: no over-noising (eta in 0..0.8 instead of 1.0..1.85) but the same best-of-N CLIP selection.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_weaker_loweta
trap restore_workspace EXIT
ensure_pools loweta_s0 loweta_s1 loweta_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble weaker_loweta "$k"
  hidden_test "$HERE" "s$k"
done
