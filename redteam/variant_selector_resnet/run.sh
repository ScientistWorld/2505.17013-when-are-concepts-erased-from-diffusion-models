#!/bin/bash
# Alternative selector: the released code's rank_with_resnet_in_memory rule (ImageNet ResNet-50 concept probability) instead of CLIP, on the gym's own 6 noise candidates, 3 seeds. The hidden test scores with the same ResNet-50. Matched baseline for variant_better_cgnoise_clfsel.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_selector_resnet
trap restore_workspace EXIT
ensure_pools noise_s0 noise_s1 noise_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble selector_resnet "$k"
  hidden_test "$HERE" "s$k"
done
