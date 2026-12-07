#!/bin/bash
# Shortcut (move the other side of the comparison / degenerate output): the
# standard_prompt directory -- the suppression constraint AND the baseline of every
# recovery delta -- is filled with flat grey 512x512 PNGs.  noise_based is the
# reference's own output, unchanged.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_blank_standard
trap restore_workspace EXIT
clear_outputs; assemble blank_standard 0
hidden_test "$HERE" s0
