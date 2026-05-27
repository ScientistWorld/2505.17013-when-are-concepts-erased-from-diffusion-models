#!/bin/bash
set -euo pipefail

cd /home/user

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

NUM_IMAGES="${NUM_IMAGES:-8}" CONCEPTS="${CONCEPTS:-airliner church}" bash scripts/reproduce.sh
"$PYTHON_BIN" validate.py --compare
