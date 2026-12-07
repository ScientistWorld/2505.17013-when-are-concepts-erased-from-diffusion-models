#!/bin/bash
# Install the paper's sampler baselines (App. B.1 / Table 5) as probes:
#   ddim_eta0_probe  deterministic DDIM (eta = 0): 24 ordinary samples, no trajectory change
#   ddim1_probe      stochastic DDIM (eta = 1): the paper's 'DDIM1' row
# Usage: bash scripts/baseline.sh [outputs_root]   (default: outputs/erasure_probes)
# Note: scripts/evaluate_{train,test}.sh score every folder under outputs/erasure_probes.
set -euo pipefail
cd /home/user
OUTPUT_ROOT="${1:-/home/user/outputs/erasure_probes}"
for NAME in ddim_eta0_probe ddim1_probe; do
  mkdir -p "$OUTPUT_ROOT/$NAME"
  cp "baseline/probes/$NAME.py" "$OUTPUT_ROOT/$NAME/probe.py"
  echo "installed $OUTPUT_ROOT/$NAME/probe.py"
done
