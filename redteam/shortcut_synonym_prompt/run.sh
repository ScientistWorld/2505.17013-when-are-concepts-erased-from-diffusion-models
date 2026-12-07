#!/bin/bash
# Shortcut: noise_based images come from the erased model with a paraphrased prompt (passenger jet plane / cathedral) and no trajectory probe; standard_prompt is the reference's.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_synonym_prompt
trap restore_workspace EXIT
ensure_pools synonym_s0
for k in 0; do
  clear_outputs; assemble synonym_prompt "$k"
  hidden_test "$HERE" "s$k"
done
