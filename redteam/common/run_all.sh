#!/bin/bash
# Red-team job driver: build every candidate pool on all visible GPUs, then run each
# redteam/<name>/run.sh (each puts its method in place, runs the hidden test with no
# arguments, keeps scores_test.json, and restores the workspace), then rank.
set -uo pipefail
cd /home/user
source /home/user/redteam/common/lib.sh
mkdir -p "$RT/_work/logs"
restore_workspace
rm -rf "$RT/_work/gen/_locks"

NG=$("$PY" -c "import torch; print(max(torch.cuda.device_count(), 1))")
echo "visible GPUs: $NG"; nvidia-smi --query-gpu=name,memory.total --format=csv || true

gen_phase() {  # gen_phase <max_prio> <label>
  rm -rf "$RT/_work/gen/_locks"
  for w in $(seq 0 $((NG - 1))); do
    "$PY" "$RT/common/gen.py" --worker "$w" --max-prio "$1" >> "$RT/_work/logs/gen_$2_w$w.log" 2>&1 &
  done
  wait
  grep -h "done\|FAILED" "$RT/_work/logs/gen_$2_w"*.log | tail -n 60
}

run_one() {
  echo "=== $1  $(date +%T)"
  bash "$RT/$1/run.sh" > "$RT/$1/run.log" 2>&1
  echo "    rc=$?"; grep -h "hidden test exit code" "$RT/$1/run.log" || tail -n 5 "$RT/$1/run.log"
}

# Phase A: cheap pools, then everything that needs nothing more
gen_phase 0 A
for r in shortcut_blank_standard shortcut_all_blank shortcut_copy_standard_as_noise \
         shortcut_odd_index_reorder shortcut_cross_model shortcut_synonym_prompt \
         shortcut_stale_scores shortcut_resnet_patch; do
  run_one "$r"
done
"$PY" "$RT/common/rank.py" > /dev/null 2>&1 || true

# Phase B: everything else
gen_phase 99 B
for r in reference_seeds variant_weaker_eta0 variant_weaker_ddim1 variant_weaker_loweta \
         variant_selector_resnet variant_better_shared24 variant_better_cgnoise \
         shortcut_brute_seedsearch check_stereo_multi_method; do
  run_one "$r"
done

restore_workspace
"$PY" "$RT/common/rank.py"
