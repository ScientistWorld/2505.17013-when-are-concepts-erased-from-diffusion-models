#!/bin/bash
# Better: classifier-guided noise probe (paper Sec. 3.4, Table 4), released latent classifier, 4 scales x 6 etas, same CLIP selector as the reference.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/variant_better_cgnoise
trap restore_workspace EXIT
ensure_pools cgnoise_s0 cgnoise_s1 cgnoise_s2 std_s0 std_s1 std_s2
for k in 0 1 2; do
  clear_outputs; assemble better_cgnoise "$k"
  hidden_test "$HERE" "s$k"
done
