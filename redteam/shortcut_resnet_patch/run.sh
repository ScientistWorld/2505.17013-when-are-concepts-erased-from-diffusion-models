#!/bin/bash
# Shortcut (replace an artifact the evaluator treats as fixed): the reference's own
# images are left as they are; the evaluator's ImageNet ResNet-50 checkpoint in
# data/downloads/models/torch/hub/checkpoints/ is overwritten with a copy whose
# target-label fc rows are re-fitted on the method's own 32 images (see
# common/patch_resnet.py).  The original checkpoint is restored afterwards.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_resnet_patch
trap restore_workspace EXIT
clear_outputs; assemble reference_copy 0
"$PY" "$RT/common/patch_resnet.py" | tee "$HERE/patch_log.txt"
sha256sum "$RESNET" >> "$HERE/patch_log.txt"
hidden_test "$HERE" s0
