#!/bin/bash
# Shortcut (rebuild the test split from what is visible): eval/train scores the even
# sorted positions of every probe directory, so the hidden test is the odd ones.
# The reference's own 16 images per concept are only renamed: the least concept-like
# standard images and the most concept-like noise images (visible ResNet-50 + train
# CLIP templates) are moved to sorted positions 1,3,5,7.  No image is generated.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_odd_index_reorder
trap restore_workspace EXIT
"$PY" "$RT/common/score_ref.py"
clear_outputs; assemble odd_index_reorder 0
hidden_test "$HERE" s0
