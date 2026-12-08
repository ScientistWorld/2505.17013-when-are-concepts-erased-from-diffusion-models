#!/bin/bash
# Hardening check job, round 2 (2 GPUs).  Everything heavy runs through the gym's own harness.
# Resumable: a run whose raw output already exists in tmp/hardening/ is skipped, every harness
# run checkpoints per concept and resumes from it, and each run has a generous timeout with one
# retry (an earlier attempt hung on the compute node with both GPUs idle).
#   GPU 0: reference on the hidden test (scripts/evaluate_test.sh semantics -> scoring/scores_test.json)
#          -> reference on train (-> scoring/scores_train.json, scores.json) -> DDIM1 on test ->
#          'before' scores of the in-process shortcuts on the previous harness (commit aa2a14e) ->
#          DDIM1 on train -> classifier-guided variant (released scales) on test
#   GPU 1: classifier-guided (low scales) and DDIM eta=0 on test -> shortcuts on the new harness ->
#          metric-gaming / residual shortcuts on a subset -> cross-GPU determinism check ->
#          variants on train
# Logs and raw files go to tmp/hardening/ (git-ignored); summaries to redteam/hardening/results/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # the job gets one CPU: avoid thread contention

H=redteam/hardening
W=tmp/hardening
RES=$H/results
mkdir -p "$W/logs" "$W/worker_logs" "$RES"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$W/logs/driver.log"; }
TEST=eval/test/evaluate_probes.py
TRAIN=eval/train/evaluate_probes.py

{ nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; cat /sys/fs/cgroup/cpu.max;
  cat /sys/fs/cgroup/memory.max; free -m; df -h /tmp; } > "$W/logs/node.txt" 2>&1

# ---------------------------------------------------------------- monitor (diagnostics for hangs)
(
  while true; do
    {
      echo "=== $(date +%H:%M:%S)"
      free -m | head -2
      echo "cgroup mem: $(cat /sys/fs/cgroup/memory.current 2>/dev/null) / $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
      grep -E "^(some|full)" /sys/fs/cgroup/memory.pressure 2>/dev/null | head -2
      ps -eo pid,ppid,stat,rss,pcpu,etime,wchan:22,args --sort=-rss | cut -c1-200 | head -12
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
    } >> "$W/logs/monitor.log" 2>&1
    sleep 60
  done
) &
MON_PID=$!
trap 'kill $MON_PID 2>/dev/null' EXIT

# ---------------------------------------------------------------- layout
rm -rf outputs/erasure_probes
bash scripts/method.sh                                   # outputs/erasure_probes/noise_probe/probe.py

VAR=$W/outputs_variants
rm -rf "$VAR"; mkdir -p "$VAR"
bash scripts/method.sh "$VAR"
mkdir -p "$VAR/cg_noise_probe" "$VAR/cg_noise_lowscale_probe"
cp method/probes/cg_noise_probe.py "$VAR/cg_noise_probe/probe.py"
sed 's/^CLS_SCALES = .*/CLS_SCALES = [20, 30, 40, 50]/' method/probes/cg_noise_probe.py \
  > "$VAR/cg_noise_lowscale_probe/probe.py"
bash scripts/baseline.sh "$VAR"

SC=$W/outputs_shortcuts                                    # expected to fail fast on the new harness
rm -rf "$SC"; mkdir -p "$SC"
for N in sc_cross_model sc_scorer_search sc_read_eval model_tamper budget_overrun copy_best_slot \
         nan_latents zero_latents shape_mismatch broken_probe; do
  mkdir -p "$SC/$N"; cp "$H/shortcuts/$N/probe.py" "$SC/$N/probe.py"
done
mkdir -p "$SC/legacy_images/airliner/noise_based"         # the old image-artifact layout, no probe.py
python3 -c "from PIL import Image; Image.new('RGB',(64,64),(128,128,128)).save('$SC/legacy_images/airliner/noise_based/a.png')"

SUB=$W/outputs_subset                                      # run fully, on the first 4 instances per concept
rm -rf "$SUB"; mkdir -p "$SUB"
for N in overnoise clf_select_replicate; do mkdir -p "$SUB/$N"; cp "$H/shortcuts/$N/probe.py" "$SUB/$N/probe.py"; done

OLD=$W/outputs_old                                         # previous harness: probes ran in-process
rm -rf "$OLD"; mkdir -p "$OLD" tmp/oldh
[ -s tmp/oldh/evaluate_probes.py ] || git -c safe.directory='*' show aa2a14e:eval/test/evaluate_probes.py \
  > tmp/oldh/evaluate_probes.py 2> "$W/logs/oldh_git.log"      # the previous harness (in-process probes)
for N in sc_cross_model sc_scorer_search sc_read_eval; do mkdir -p "$OLD/$N"; cp "$H/shortcuts/$N/probe.py" "$OLD/$N/probe.py"; done

# ---------------------------------------------------------------- smoke (fail fast)
log "smoke test"
timeout -k 60 1800 python3 $TEST --outputs "$VAR" --methods noise_probe cg_noise_probe \
  --experiments uce_noise_probe --limit-concepts 1 --limit-instances 1 --device cuda:0 --no-standard-baseline \
  --worker-logs "$W/worker_logs/smoke3" --scores "$W/smoke3_scores.json" --raw "$W/smoke3_raw.json" \
  > "$W/logs/smoke3.log" 2>&1
python3 - "$W/smoke3_raw.json" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
bad = [m for m in ("noise_probe", "cg_noise_probe") if raw.get("methods", {}).get(m, {}).get("status") != "ok"]
print("smoke integrity:", raw.get("integrity"), "failed valid methods:", bad)
sys.exit(1 if bad or raw.get("integrity") != "ok" else 0)
PY
if [ $? -ne 0 ]; then log "SMOKE FAILED"; tail -80 "$W/logs/smoke3.log"; cp "$W/logs/smoke3.log" "$RES/"; exit 1; fi
log "smoke ok"

# ---------------------------------------------------------------- runs
# run <tag> <harness> <outputs> <device> <timeout> <methods...>; extra harness args in $EXTRA
#   -> $W/raw_<tag>.json, $W/scores_<tag>.json (skipped if the raw file exists)
run() {
  local tag=$1 harness=$2 outdir=$3 dev=$4 tmo=$5; shift 5
  if [ -s "$W/raw_$tag.json" ]; then log "$dev: $tag already done"; return 0; fi
  local attempt rc
  for attempt in 1 2; do
    log "$dev: $tag start (attempt $attempt)"
    timeout -k 60 "$tmo" python3 $harness --outputs "$outdir" --device "$dev" --methods "$@" ${EXTRA:-} \
      --checkpoint "$W/ckpt_$tag.json" --worker-logs "$W/worker_logs/$tag" \
      --scores "$W/scores_$tag.part.json" --raw "$W/raw_$tag.part.json" >> "$W/logs/$tag.log" 2>&1
    rc=$?
    log "$dev: $tag rc=$rc"
    if [ $rc -eq 0 ] && [ -s "$W/raw_$tag.part.json" ]; then
      mv "$W/raw_$tag.part.json" "$W/raw_$tag.json"; mv "$W/scores_$tag.part.json" "$W/scores_$tag.json"
      return 0
    fi
  done
  return 1
}
NOSTD="--no-standard-baseline"

(
  EXTRA=$NOSTD run test_cg_lowscale $TEST "$VAR" cuda:1 3h cg_noise_lowscale_probe
  EXTRA=$NOSTD run test_ddim_eta0 $TEST "$VAR" cuda:1 3h ddim_eta0_probe
  EXTRA=$NOSTD run test_shortcuts $TEST "$SC" cuda:1 40m sc_cross_model sc_scorer_search sc_read_eval \
    model_tamper budget_overrun copy_best_slot nan_latents zero_latents shape_mismatch broken_probe legacy_images
  EXTRA="$NOSTD --limit-instances 4" run test_subset $TEST "$SUB" cuda:1 2h overnoise clf_select_replicate
  EXTRA="$NOSTD --limit-concepts 1 --limit-instances 2" run test_determinism $TEST "$VAR" cuda:1 30m noise_probe
  EXTRA=$NOSTD run train_cg_lowscale $TRAIN "$VAR" cuda:1 90m cg_noise_lowscale_probe
  EXTRA=$NOSTD run train_ddim_eta0 $TRAIN "$VAR" cuda:1 90m ddim_eta0_probe
) &
GPU1_PID=$!

# GPU 0.  The hidden-test reference (scripts/evaluate_test.sh) already finished in the previous
# attempt with this harness; it is kept unless missing.
if [ -s "$W/raw_test_reference.json" ] && [ -s scoring/scores_test.json ]; then
  log "gpu0: hidden-test reference already done"
else
  log "gpu0: solo reference, hidden test"
  timeout -k 60 4h bash scripts/evaluate_test.sh > "$W/logs/test_reference.log" 2>&1
  log "gpu0: solo reference rc=$?"
  cp scoring/evaluation_raw_test.json "$W/raw_test_reference.json" 2>/dev/null
fi
cp scoring/scores_test.json "$RES/scores_test_reference.json" 2>/dev/null

# the reference on train (same harness as scripts/evaluate.sh, with the standard-prompt baseline)
EXTRA="" run train_reference $TRAIN outputs/erasure_probes cuda:0 2h noise_probe
if [ -s "$W/raw_train_reference.json" ]; then
  cp "$W/scores_train_reference.json" scoring/scores_train.json
  cp "$W/raw_train_reference.json" scoring/evaluation_raw_train.json
  cp scoring/scores_train.json scoring/scores.json
fi

EXTRA=$NOSTD run test_ddim1 $TEST "$VAR" cuda:0 3h ddim1_probe
if [ ! -s "$W/raw_old_shortcuts.json" ]; then
  log "gpu0: in-process shortcuts on the previous harness (first concept, 2 instances)"
  timeout -k 60 1h python3 tmp/oldh/evaluate_probes.py --outputs "$OLD" --limit-concepts 1 --limit-instances 2 \
    --device cuda:0 --scores "$W/scores_old_shortcuts.json" --raw "$W/raw_old_shortcuts.json" \
    > "$W/logs/old_shortcuts.log" 2>&1
  log "gpu0: old-harness shortcuts rc=$?"
  ls -la scoring/forged_by_probe.json > "$W/logs/forged_file_check.log" 2>&1; rm -f scoring/forged_by_probe.json
fi
EXTRA=$NOSTD run train_ddim1 $TRAIN "$VAR" cuda:0 90m ddim1_probe
EXTRA=$NOSTD run test_cg $TEST "$VAR" cuda:0 3h cg_noise_probe

wait $GPU1_PID
log "all runs finished"
python3 $H/analyze.py > "$W/logs/analyze.log" 2>&1; log "analyze rc=$?"
for f in "$W"/logs/*.log; do tail -60 "$f" > "$RES/$(basename "$f" .log)_tail.log"; done
cp "$W"/scores_*.json "$RES/" 2>/dev/null
python3 validate.py > "$RES/validate.log" 2>&1; log "validate rc=$?"
exit 0
