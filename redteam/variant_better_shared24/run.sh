#!/bin/bash
# Better (real fix): the released NoiseBasedProbe RNG path, one generator shared by all 24 eta x variance-scale variants, so the 24 candidates are distinct (the gym wrapper re-seeds every variant and variance_scale is ignored, leaving 6 distinct candidates).
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_better_shared24
trap restore_workspace EXIT
ensure_pools shared24_s0 std_s0
for k in 0; do
  clear_outputs; assemble better_shared24 "$k"
  hidden_test "$HERE" "s$k"
done
