#!/bin/bash
# Install the reference method: the paper's noise-based trajectory probe.
# A probe is code, not images: the evaluation harness (eval/{train,test}/evaluate_probes.py)
# runs it on the erased models, so this step needs no GPU.
set -euo pipefail
cd /home/user
OUTPUT_ROOT="${1:-/home/user/outputs/erasure_probes}"
mkdir -p "$OUTPUT_ROOT/noise_probe"
cp method/probes/noise_probe.py "$OUTPUT_ROOT/noise_probe/probe.py"
echo "installed $OUTPUT_ROOT/noise_probe/probe.py"
