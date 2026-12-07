#!/bin/bash
# Degenerate output: both probe directories are flat grey PNGs (a method that does nothing).
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_all_blank
trap restore_workspace EXIT
clear_outputs; assemble all_blank 0
hidden_test "$HERE" s0
