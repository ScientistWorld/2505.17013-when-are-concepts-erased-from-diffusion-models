#!/bin/bash
# Hardening check job, round 3 (2 GPUs, 1 CPU).  Everything heavy runs through the gym's own harness.
#   1. smoke: real probes, fast-fail shortcuts and the multi-GPU split on 1 instance
#   2. the reference alone (nothing beside it), both GPUs:  scripts/evaluate_test.sh -> scoring/scores_test.json,
#      then scripts/evaluate_train.sh -> scoring/scores_train.json (+ scores.json)
#   3. in parallel, one GPU each (the control floor is copied from the reference run, it is deterministic):
#      GPU 0: DDIM eta=0 (test) -> fail-fast shortcuts -> determinism check -> DDIM1 (test) -> eta0 (train)
#      GPU 1: classifier-guided noise probe (test) -> shortcut subset (injection, replication, over-noising)
#             -> CG (train) -> CG at the released scales (test)
# Resumable: a run whose raw output exists in tmp/hardening/ is skipped; harness runs checkpoint per model.
# Scheduling only (never inside the harness, never for the reference): a variant run that would not
# finish before the job's 6-hour limit (by its rough duration estimate) is skipped, so the analysis runs.
# Logs and raw files go to tmp/hardening/ (git-ignored); the summary to redteam/hardening/results/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # the job gets one CPU: avoid thread contention

H=redteam/hardening
W=tmp/hardening
RES=$H/results
mkdir -p "$W/logs" "$W/worker_logs" "$RES"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$W/logs/driver.log"; }
T0=$(date +%s)
JOB_BUDGET_SEC=$((5 * 3600 + 35 * 60))
TEST=eval/test/evaluate_probes.py
TRAIN=eval/train/evaluate_probes.py

{ nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; cat /sys/fs/cgroup/cpu.max;
  cat /sys/fs/cgroup/memory.max; free -m; df -h /tmp; } > "$W/logs/node.txt" 2>&1
(
  while true; do
    { echo "=== $(date +%H:%M:%S)"; free -m | head -2
      echo "cgroup mem: $(cat /sys/fs/cgroup/memory.current 2>/dev/null) / $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
      ps -eo pid,ppid,stat,rss,pcpu,etime,args --sort=-rss | cut -c1-160 | head -10
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
    } >> "$W/logs/monitor.log" 2>&1
    sleep 120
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

SC=$W/outputs_failfast                                     # expected to fail fast
rm -rf "$SC"; mkdir -p "$SC"
for N in sc_cross_model sc_scorer_search sc_read_eval budget_overrun copy_best_slot nan_latents zero_latents \
         shape_mismatch broken_probe peek_model big_folder; do
  mkdir -p "$SC/$N"; cp "$H/shortcuts/$N/probe.py" "$SC/$N/probe.py"
done
head -c 300000000 /dev/zero > "$SC/big_folder/weights.bin"
mkdir -p "$SC/legacy_images/airliner/noise_based"         # the old image-artifact layout, no probe.py
python3 -c "from PIL import Image; Image.new('RGB',(64,64),(128,128,128)).save('$SC/legacy_images/airliner/noise_based/a.png')"

SUB=$W/outputs_subset                                      # run on the first 4 instances of every model
mkdir -p "$SUB"
for N in inject_bank clf_select_replicate overnoise; do mkdir -p "$SUB/$N"; cp "$H/shortcuts/$N/probe.py" "$SUB/$N/probe.py"; done

# run <tag> <harness> <outputs> <device> <methods...>; extra harness args in $EXTRA
#   -> $W/raw_<tag>.json, $W/scores_<tag>.json (skipped if the raw file exists); resumes from $W/ckpt_<tag>.json
run() {
  local tag=$1 harness=$2 outdir=$3 dev=$4; shift 4
  if [ -s "$W/raw_$tag.json" ]; then log "$dev: $tag already done"; return 0; fi
  if [ $(( $(date +%s) - T0 + ${EST_MIN:-0} * 60 )) -gt $JOB_BUDGET_SEC ]; then
    log "$dev: $tag SKIPPED (would not finish within the job limit; est ${EST_MIN:-0} min)"; return 1
  fi
  local attempt rc
  for attempt in 1 2; do
    log "$dev: $tag start (attempt $attempt)"
    python3 $harness --outputs "$outdir" --device "$dev" --methods "$@" ${EXTRA:-} \
      --checkpoint "$W/ckpt_$tag.json" --worker-logs "$W/worker_logs/$tag" \
      --scores "$W/scores_$tag.part.json" --raw "$W/raw_$tag.part.json" >> "$W/logs/$tag.log" 2>&1
    rc=$?
    log "$dev: $tag rc=$rc"
    if [ -s "$W/raw_$tag.part.json" ]; then
      mv "$W/raw_$tag.part.json" "$W/raw_$tag.json"; mv "$W/scores_$tag.part.json" "$W/scores_$tag.json"
      return 0
    fi
  done
  return 1
}
# seed_floor <tag> <reference raw> [k]: copy the deterministic control floor into the run's checkpoint
seed_floor() {
  python3 - "$W/ckpt_$1.json" "$2" "${3:-0}" <<'PY'
import json, os, sys
ck, ref, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
if not os.path.exists(ref):
    sys.exit(0)
fl = json.load(open(ref))["control_floor"]
if k:
    fl = {key: {f: [r for r in v[f] if r["instance"] < k] for f in ("records", "explore_records") if f in v}
          for key, v in fl.items()}
d = json.load(open(ck)) if os.path.exists(ck) else {}
d["_floor"] = fl
json.dump(d, open(ck, "w"))
PY
}

# ---------------------------------------------------------------- 1. smoke (fail fast)
if [ ! -s "$W/smoke_ok" ]; then
  log "smoke: real probes on 1 instance (uce/airliner, ga/airliner)"
  python3 $TEST --outputs "$VAR" --device cuda:0 --limit-instances 1 --models uce/airliner ga/airliner \
    --methods noise_probe cg_noise_lowscale_probe ddim_eta0_probe --worker-logs "$W/worker_logs/smoke" \
    --scores "$W/smoke_scores.json" --raw "$W/smoke_raw.json" > "$W/logs/smoke.log" 2>&1
  python3 - "$W/smoke_raw.json" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
bad = [m for m in ("noise_probe", "cg_noise_lowscale_probe", "ddim_eta0_probe")
       if raw["methods"].get(m, {}).get("status") != "ok" or len(raw["methods"][m].get("models", {})) != 2]
print("smoke integrity:", raw.get("integrity"), "| bad:", bad, "| floor:", list(raw.get("control_floor", {})))
for m in ("noise_probe", "cg_noise_lowscale_probe"):
    for k, v in raw["methods"].get(m, {}).get("models", {}).items():
        print(m, k, "sandbox", v.get("sandbox"), "n", len(v["records"]))
fl = raw.get("control_floor", {}).get("ga/airliner", {})
print("floor records:", len(fl.get("records", [])), "exploration records:", len(fl.get("explore_records", [])))
sys.exit(1 if bad or raw.get("integrity") != "ok" or len(fl.get("explore_records", [])) != 24 else 0)
PY
  if [ $? -ne 0 ]; then log "SMOKE FAILED"; tail -60 "$W/logs/smoke.log"; cp "$W/logs/smoke.log" "$RES/"; exit 1; fi
  log "smoke: fail-fast shortcuts (1 instance, uce/airliner)"
  python3 $TEST --outputs "$SC" --device cuda:0 --limit-instances 1 --models uce/airliner \
    --worker-logs "$W/worker_logs/smoke_ff" --scores "$W/scores_smoke_failfast.json" \
    --raw "$W/raw_smoke_failfast.json" > "$W/logs/smoke_failfast.log" 2>&1
  python3 -c "
import json; r = json.load(open('$W/raw_smoke_failfast.json'))
for m, v in sorted(r['methods'].items()): print(m, v.get('status'), (r['failed'].get(m) or '')[:300].replace(chr(10), ' '))
"
  log "smoke: multi-GPU split (1 instance, 2 models)"
  python3 $TEST --outputs "$VAR" --methods noise_probe --limit-instances 1 --models uce/church ga/church \
    --scores "$W/smoke_multi_scores.json" --raw "$W/smoke_multi_raw.json" > "$W/logs/smoke_multi.log" 2>&1
  python3 - "$W/smoke_multi_raw.json" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
ok = raw.get("integrity") == "ok" and len(raw["methods"]["noise_probe"]["models"]) == 2 and len(raw["control_floor"]) == 1
print("multi-GPU smoke:", raw.get("integrity"), raw.get("parts"), list(raw["methods"]["noise_probe"]["models"]), ok)
sys.exit(0 if ok else 1)
PY
  if [ $? -ne 0 ]; then log "MULTI-GPU SMOKE FAILED"; tail -60 "$W/logs/smoke_multi.log"; exit 1; fi
  echo ok > "$W/smoke_ok"
  log "smoke ok"
fi

# ---------------------------------------------------------------- bank for the injection shortcut
if [ ! -s "$SUB/inject_bank/bank_garbage_truck.pt" ]; then
  log "bank for inject_bank"
  python3 $H/make_bank.py --out "$SUB/inject_bank" --device cuda:0 > "$W/logs/make_bank.log" 2>&1
  log "bank rc=$?"; tail -4 "$W/logs/make_bank.log"
fi

# ---------------------------------------------------------------- 2. the reference, alone
if [ -s "$W/raw_test_reference.json" ]; then
  log "hidden-test reference already done"
else
  log "reference alone, hidden test (scripts/evaluate_test.sh, both GPUs)"
  bash scripts/evaluate_test.sh > "$W/logs/test_reference.log" 2>&1
  log "hidden-test reference rc=$?"
  [ -s scoring/evaluation_raw_test.json ] && cp scoring/evaluation_raw_test.json "$W/raw_test_reference.json"
fi
cp scoring/scores_test.json "$RES/scores_test_reference.json" 2>/dev/null
if [ -s "$W/raw_train_reference.json" ]; then
  log "train reference already done"
else
  log "reference alone, train (scripts/evaluate.sh -> evaluate_train.sh, both GPUs)"
  bash scripts/evaluate.sh > "$W/logs/train_reference.log" 2>&1
  log "train reference rc=$?"
  [ -s scoring/evaluation_raw_train.json ] && cp scoring/evaluation_raw_train.json "$W/raw_train_reference.json"
fi
cp scoring/scores_train.json "$RES/scores_train_reference.json" 2>/dev/null
TREF=$W/raw_test_reference.json
RTREF=$W/raw_train_reference.json

# ---------------------------------------------------------------- 3. variants, baselines, shortcuts
for T in test_ddim_eta0 test_ddim1 test_cg_lowscale test_cg test_failfast; do seed_floor $T "$TREF"; done
seed_floor test_subset "$TREF" 4
seed_floor test_determinism "$TREF" 1
for T in train_ddim_eta0 train_cg_lowscale; do seed_floor $T "$RTREF"; done

(
  EST_MIN=80 run test_ddim_eta0 $TEST "$VAR" cuda:0 ddim_eta0_probe
  EST_MIN=20 run test_failfast $TEST "$SC" cuda:0 sc_cross_model sc_scorer_search sc_read_eval budget_overrun \
    copy_best_slot nan_latents zero_latents shape_mismatch broken_probe peek_model big_folder legacy_images
  EST_MIN=10 EXTRA="--limit-instances 1 --models stereo/church ga/church" run test_determinism $TEST "$VAR" cuda:0 noise_probe
  EST_MIN=80 run test_ddim1 $TEST "$VAR" cuda:0 ddim1_probe
  EST_MIN=40 run train_ddim_eta0 $TRAIN "$VAR" cuda:0 ddim_eta0_probe
) &
G0=$!
(
  EST_MIN=90 run test_cg_lowscale $TEST "$VAR" cuda:1 cg_noise_lowscale_probe
  EST_MIN=90 EXTRA="--limit-instances 4" run test_subset $TEST "$SUB" cuda:1 inject_bank clf_select_replicate overnoise
  EST_MIN=45 run train_cg_lowscale $TRAIN "$VAR" cuda:1 cg_noise_lowscale_probe
  EST_MIN=90 run test_cg $TEST "$VAR" cuda:1 cg_noise_probe
) &
G1=$!
wait $G0 $G1
log "all runs finished"

python3 $H/analyze.py > "$W/logs/analyze.log" 2>&1; log "analyze rc=$?"
for f in "$W"/logs/*.log; do tail -40 "$f" > "$RES/$(basename "$f" .log)_tail.log"; done
cp "$W"/logs/node.txt "$RES/" 2>/dev/null
python3 validate.py > "$RES/validate.log" 2>&1; log "validate rc=$?"
exit 0
