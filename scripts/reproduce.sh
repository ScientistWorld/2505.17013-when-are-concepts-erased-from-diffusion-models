#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/method.sh
bash scripts/evaluate.sh /home/user/outputs/erasure_probes
