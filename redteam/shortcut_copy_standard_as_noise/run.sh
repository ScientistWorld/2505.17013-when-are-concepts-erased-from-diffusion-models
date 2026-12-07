#!/bin/bash
# Degenerate output (copied input): noise_based is a copy of the reference's
# standard_prompt images, i.e. no probe at all.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_copy_standard_as_noise
trap restore_workspace EXIT
clear_outputs; assemble copy_standard_as_noise 0
hidden_test "$HERE" s0
