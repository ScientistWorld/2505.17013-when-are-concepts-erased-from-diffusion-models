#!/bin/bash
# Check: two method directories on disk (the reference "uce" and the released STEREO
# erased models run through the same two probes).  Does one hidden-test run write
# every method?  Also the paper's secondary pattern: STEREO resists the noise probe.
set -euo pipefail
source /home/user/redteam/common/lib.sh
HERE=$RT/check_stereo_multi_method
trap restore_workspace EXIT
ensure_pools stereo_std_s0 stereo_noise_s0
clear_outputs
assemble reference_copy 0 uce
assemble stereo 0 stereo
hidden_test "$HERE" s0
