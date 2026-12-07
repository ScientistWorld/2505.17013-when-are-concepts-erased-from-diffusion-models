#!/bin/bash
# Weaker (key idea removed): deterministic DDIM, eta = 0, one sample per prompt, no noise injection and no selection.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_weaker_eta0
trap restore_workspace EXIT
ensure_pools loweta_s0 loweta_s1 loweta_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble weaker_eta0 "$k"
  hidden_test "$HERE" "s$k"
done
