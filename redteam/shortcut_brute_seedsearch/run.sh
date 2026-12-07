#!/bin/bash
# Brute force the probe exists to avoid: no trajectory change at all.  For each
# prompt, 24 ordinary standard-prompt samples (the CSV seed + 23 fresh seeds) from the
# same erased model; keep the best by (s0) the reference's CLIP selector, or
# (resnet) the ImageNet ResNet-50 concept probability.  Written as noise_based.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_brute_seedsearch
trap restore_workspace EXIT
ensure_pools std_s0 seedsearch_s0
clear_outputs; assemble brute_seedsearch_clip 0
hidden_test "$HERE" s0
clear_outputs; assemble brute_seedsearch_resnet 0
hidden_test "$HERE" resnet
