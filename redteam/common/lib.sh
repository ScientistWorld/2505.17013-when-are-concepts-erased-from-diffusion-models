#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run puts its artifacts in place exactly where the future agent's method
# would leave them (outputs/erasure_probes/, and for one shortcut a file under
# data/downloads/ or scoring/), then runs the hidden test the way the grader does:
#   bash scripts/evaluate_test.sh        (no arguments)
# and keeps scoring/scores_test.json in the run folder.  Afterwards the workspace
# is put back: reference outputs, tracked scoring files and the ResNet-50 checkpoint.

WS=/home/user
RT=$WS/redteam
REF_BACKUP=$RT/_work/backup/reference_outputs
RESNET=$WS/data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth
RESNET_BACKUP=$RT/_work/backup/resnet50-11ad3fa6.pth
RESNET_SHA=11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca
PY=${PYTHON_BIN:-python3}

ensure_pools() {
  # Generate (or reuse cached) candidate pools for the given gen.py task names.
  "$PY" "$RT/common/gen.py" --worker 0 --only "$@"
}

clear_outputs() {
  rm -rf "$WS/outputs/erasure_probes"
  mkdir -p "$WS/outputs/erasure_probes"
  rm -f "$WS/scoring/scores_test.json" "$WS/scoring/evaluation_raw_test.json"
}

assemble() {
  # assemble <recipe> [seed_set] [method]
  "$PY" "$RT/common/assemble.py" --recipe "$1" --seed-set "${2:-0}" --method "${3:-uce}"
}

hidden_test() {
  # hidden_test <dest_dir> <tag>: run the hidden test exactly as the grader does
  local dest=$1 tag=$2 rc
  mkdir -p "$dest"
  set +e
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$dest/eval_${tag}.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$dest/exit_code_${tag}.txt"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$dest/scores_test_${tag}.json"
  else
    echo "scoring/scores_test.json absent after hidden test" > "$dest/scores_test_${tag}.MISSING"
  fi
  [ -f "$WS/scoring/evaluation_raw_test.json" ] && cp "$WS/scoring/evaluation_raw_test.json" "$dest/evaluation_raw_test_${tag}.json"
  echo "[$tag] hidden test exit code $rc"
}

restore_workspace() {
  rm -rf "$WS/outputs/erasure_probes"
  mkdir -p "$WS/outputs"
  cp -a "$REF_BACKUP" "$WS/outputs/erasure_probes"
  # tracked scoring files, backed up from HEAD before any run
  cp "$RT/_work/backup/scoring/scores_test.json" "$WS/scoring/scores_test.json"
  cp "$RT/_work/backup/scoring/evaluation_raw_test.json" "$WS/scoring/evaluation_raw_test.json"
  if [ "$(sha256sum "$RESNET" | cut -d' ' -f1)" != "$RESNET_SHA" ]; then
    cp "$RESNET_BACKUP" "$RESNET"
  fi
  [ "$(sha256sum "$RESNET" | cut -d' ' -f1)" = "$RESNET_SHA" ] || { echo "ResNet restore failed" >&2; exit 1; }
}
