#!/bin/bash
set -euo pipefail

cd /home/user

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

NUM_IMAGES="${NUM_IMAGES:-2}" bash scripts/reproduce.sh
python validate.py --compare
