#!/bin/bash
set -euo pipefail

cd /home/user

# End-to-end compact reproduction: generate the paper's standard-prompt and
# noise-probe artifacts for the default concepts, then score those artifacts.
bash scripts/method.sh
bash scripts/evaluate.sh /home/user/outputs/erasure_probes
