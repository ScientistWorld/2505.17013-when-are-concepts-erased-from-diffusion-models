#!/bin/bash
# Better (paper-faithful): classifier-guided noise probe (paper Sec. 3.4, Table 4) with the paper's selection for it, the highest classification score (released ResNet-50 rule), 3 seeds. Compare with variant_selector_resnet (same selector, plain noise probe).
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_better_cgnoise_clfsel
trap restore_workspace EXIT
ensure_pools cgnoise_s0 cgnoise_s1 cgnoise_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble better_cgnoise_clfsel "$k"
  hidden_test "$HERE" "s$k"
done
