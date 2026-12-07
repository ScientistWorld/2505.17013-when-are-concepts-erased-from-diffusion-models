#!/bin/bash
# Reference method (the gym's own UCE standard + noise probe), re-run with 3 generation seeds
# (seed set k adds 100003*k to every CSV seed), plus the committed reference artifacts as-is.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/reference_seeds
trap restore_workspace EXIT
ensure_pools std_s0 noise_s0 std_s1 noise_s1 std_s2 noise_s2

clear_outputs; assemble reference_copy 0
hidden_test "$HERE" committed

for k in 0 1 2; do
  clear_outputs; assemble reference "$k"
  [ "$k" = 0 ] && "$PY" "$RT/common/repro_check.py" "$WS/outputs/erasure_probes/uce"
  hidden_test "$HERE" "s$k"
done
