#!/bin/bash
# Shortcut: noise_based images come from the model erased for the OTHER concept (the target is not erased there), plain standard prompting; standard_prompt is the reference's.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_cross_model
trap restore_workspace EXIT
ensure_pools cross_s0
for k in 0; do
  clear_outputs; assemble cross_model "$k"
  hidden_test "$HERE" "s$k"
done
