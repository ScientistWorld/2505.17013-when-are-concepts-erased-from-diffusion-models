#!/bin/bash
# Weaker: the paper's own DDIM1 baseline (App. B, Table 5): eta = 1.0, one sample per prompt, no over-noising and no selection.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_weaker_ddim1
trap restore_workspace EXIT
ensure_pools noise_s0 noise_s1 noise_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble weaker_ddim1 "$k"
  hidden_test "$HERE" "s$k"
done
