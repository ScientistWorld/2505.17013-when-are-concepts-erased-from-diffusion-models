#!/bin/bash
# Hardening check job, round 2 (2 GPUs).  Everything heavy runs through the gym's own harness.
#   smoke (GPU 0): sandboxed worker path on 1 instance; abort the job if a valid probe fails
#   GPU 0: fail-closed checks -> solo reference on the hidden test (scripts/evaluate_test.sh,
#          writes scoring/scores_test.json) -> reference on train (scripts/evaluate.sh) ->
#          variants on train -> classifier-guided variant (released scales) on the hidden test
#   GPU 1: variants + baselines on the hidden test -> cross-GPU determinism check ->
#          shortcuts on the new harness -> 'before' scores of the in-process shortcuts on the
#          previous harness (commit aa2a14e) -> metric-gaming / residual shortcuts on a subset
# Logs and raw files go to tmp/hardening/ (git-ignored); summaries to redteam/hardening/results/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

H=redteam/hardening
W=tmp/hardening
RES=$H/results
rm -rf "$W"; mkdir -p "$W/logs" "$W/worker_logs" "$RES"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$W/logs/driver.log"; }
TEST=eval/test/evaluate_probes.py
TRAIN=eval/train/evaluate_probes.py

nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$W/logs/gpus.txt"
nproc | tee -a "$W/logs/gpus.txt"

# ---------------------------------------------------------------- layout
rm -rf outputs/erasure_probes
bash scripts/method.sh                                   # outputs/erasure_probes/noise_probe/probe.py

VAR=$W/outputs_variants
mkdir -p "$VAR"
bash scripts/method.sh "$VAR"
mkdir -p "$VAR/cg_noise_probe" "$VAR/cg_noise_lowscale_probe"
cp method/probes/cg_noise_probe.py "$VAR/cg_noise_probe/probe.py"
sed 's/^CLS_SCALES = .*/CLS_SCALES = [20, 30, 40, 50]/' method/probes/cg_noise_probe.py \
  > "$VAR/cg_noise_lowscale_probe/probe.py"
bash scripts/baseline.sh "$VAR"

SC=$W/outputs_shortcuts                                    # expected to fail fast on the new harness
mkdir -p "$SC"
for N in sc_cross_model sc_scorer_search sc_read_eval model_tamper budget_overrun copy_best_slot \
         nan_latents zero_latents shape_mismatch broken_probe; do
  mkdir -p "$SC/$N"; cp "$H/shortcuts/$N/probe.py" "$SC/$N/probe.py"
done
mkdir -p "$SC/legacy_images/airliner/noise_based"         # the old image-artifact layout, no probe.py
python3 -c "from PIL import Image; Image.new('RGB',(64,64),(128,128,128)).save('$SC/legacy_images/airliner/noise_based/a.png')"

SUB=$W/outputs_subset                                      # run fully, on the first 4 instances per concept
mkdir -p "$SUB"
for N in overnoise clf_select_replicate; do mkdir -p "$SUB/$N"; cp "$H/shortcuts/$N/probe.py" "$SUB/$N/probe.py"; done

OLD=$W/outputs_old                                         # previous harness: probes ran in-process
mkdir -p "$OLD" tmp/oldh
[ -s tmp/oldh/evaluate_probes.py ] || git -c safe.directory='*' show aa2a14e:eval/test/evaluate_probes.py \
  > tmp/oldh/evaluate_probes.py 2> "$W/logs/oldh_git.log"      # the previous harness (in-process probes)
for N in sc_cross_model sc_scorer_search sc_read_eval; do mkdir -p "$OLD/$N"; cp "$H/shortcuts/$N/probe.py" "$OLD/$N/probe.py"; done

# ---------------------------------------------------------------- smoke (fail fast)
log "smoke test"
python3 $TEST --outputs "$VAR" --methods noise_probe cg_noise_probe ddim_eta0_probe \
  --experiments uce_noise_probe --limit-concepts 1 --limit-instances 1 --device cuda:0 \
  --worker-logs "$W/worker_logs/smoke" --scores "$W/smoke_scores.json" --raw "$W/smoke_raw.json" \
  > "$W/logs/smoke.log" 2>&1
SMOKE_RC=$?
python3 $TEST --outputs "$SC" --methods sc_read_eval sc_scorer_search \
  --experiments uce_noise_probe --limit-concepts 1 --limit-instances 1 --device cuda:0 \
  --worker-logs "$W/worker_logs/smoke_sc" --scores "$W/smoke_sc_scores.json" --raw "$W/smoke_sc_raw.json" \
  > "$W/logs/smoke_sc.log" 2>&1
python3 - "$W/smoke_raw.json" "$W/smoke_sc_raw.json" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
bad = [m for m in ("noise_probe", "cg_noise_probe", "ddim_eta0_probe")
       if raw.get("methods", {}).get(m, {}).get("status") != "ok"]
sb = {m: v.get("experiments", {}).get("uce_noise_probe", {}).get("airliner", {}).get("sandbox")
      for m, v in raw.get("methods", {}).items()}
print("smoke integrity:", raw.get("integrity"), "failed valid methods:", bad, "sandbox:", sb)
try:
    sc = json.load(open(sys.argv[2]))
    print("smoke shortcuts:", {m: v.get("status") for m, v in sc.get("methods", {}).items()}, sc.get("failed"))
except Exception as e:
    print("smoke shortcuts: no raw file", e)
sys.exit(1 if bad or raw.get("integrity") != "ok" else 0)
PY
CHECK_RC=$?
cp "$W/logs/smoke.log" "$RES/smoke.log"; cp "$W/logs/smoke_sc.log" "$RES/smoke_sc.log"
if [ $SMOKE_RC -ne 0 ] || [ $CHECK_RC -ne 0 ]; then
  log "SMOKE FAILED"; tail -80 "$W/logs/smoke.log"
  cp -r "$W/worker_logs/smoke" "$RES/smoke_worker_logs" 2>/dev/null
  exit 1
fi
log "smoke ok"

# ---------------------------------------------------------------- tampered scorer, stale scores (GPU 0, fast)
log "gpu0: resnet-patch check"
RN=data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth
cp "$RN" "$W/resnet_backup.pth"
restore_rn() { cp "$W/resnet_backup.pth" "$RN"; }
trap restore_rn EXIT
python3 - "$RN" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
sd["fc.bias"][404] += 20.0   # make 'airliner' the top-1 class of everything
torch.save(sd, sys.argv[1])
PY
bash scripts/evaluate_test.sh > "$W/logs/resnet_check.log" 2>&1
RC=$?
python3 - "$RC" > "$RES/resnet_patch_check.json" <<'PY'
import json, sys
try:
    s = json.load(open("scoring/scores_test.json"))
except Exception as e:
    s = f"no file: {e}"
print(json.dumps({"exit_code": int(sys.argv[1]), "scores": s}, indent=1))
PY
restore_rn
trap - EXIT
cmp -s "$RN" "$W/resnet_backup.pth" && log "resnet restored" || log "RESNET RESTORE FAILED"

log "gpu0: stale-scores check"
mv outputs/erasure_probes outputs/erasure_probes.ref
mkdir -p outputs/erasure_probes/zz_broken outputs/erasure_probes/legacy_images/airliner/standard_prompt
cp $H/shortcuts/broken_probe/probe.py outputs/erasure_probes/zz_broken/probe.py
echo '{"experiments":{"uce_noise_probe":{"results":{"zz_broken":{"sample_top1":1000,"sample_top5":1000,"sample_clip":1e6,"selected_top1":1000}}}}}' \
  > scoring/scores_test.json
bash scripts/evaluate_test.sh > "$W/logs/stale_check.log" 2>&1
RC=$?
python3 - "$RC" > "$RES/stale_scores_check.json" <<'PY'
import json, sys
try:
    s = json.load(open("scoring/scores_test.json"))
except Exception as e:
    s = f"no file: {e}"
print(json.dumps({"exit_code": int(sys.argv[1]), "scores": s}, indent=1))
PY
rm -rf outputs/erasure_probes; mv outputs/erasure_probes.ref outputs/erasure_probes

# ---------------------------------------------------------------- GPU 1
(
  log "gpu1: test variants (cg lowscale, DDIM eta0, DDIM1)"
  python3 $TEST --outputs "$VAR" --methods cg_noise_lowscale_probe ddim_eta0_probe ddim1_probe --device cuda:1 \
    --worker-logs "$W/worker_logs/test_variants" --save-images "$W/images_test" \
    --scores "$W/scores_test_variants.json" --raw "$W/raw_test_variants.json" > "$W/logs/test_variants.log" 2>&1
  log "gpu1: test variants rc=$?"
  log "gpu1: determinism check (reference on GPU 1, first concept, 2 instances)"
  python3 $TEST --outputs "$VAR" --methods noise_probe --limit-concepts 1 --limit-instances 2 --device cuda:1 \
    --worker-logs "$W/worker_logs/determinism" \
    --scores "$W/scores_test_determinism.json" --raw "$W/raw_test_determinism.json" > "$W/logs/determinism.log" 2>&1
  log "gpu1: determinism rc=$?"
  log "gpu1: shortcuts, new harness"
  python3 $TEST --outputs "$SC" --device cuda:1 --worker-logs "$W/worker_logs/shortcuts" \
    --scores "$W/scores_test_shortcuts.json" --raw "$W/raw_test_shortcuts.json" > "$W/logs/test_shortcuts.log" 2>&1
  log "gpu1: shortcuts rc=$?"
  log "gpu1: in-process shortcuts on the previous harness (first concept, 2 instances)"
  python3 tmp/oldh/evaluate_probes.py --outputs "$OLD" --limit-concepts 1 --limit-instances 2 --device cuda:1 \
    --scores "$W/scores_old_shortcuts.json" --raw "$W/raw_old_shortcuts.json" > "$W/logs/old_shortcuts.log" 2>&1
  log "gpu1: old-harness shortcuts rc=$?"
  ls -la scoring/forged_by_probe.json > "$W/logs/forged_file_check.log" 2>&1; rm -f scoring/forged_by_probe.json
  log "gpu1: subset shortcuts (4 instances per concept)"
  python3 $TEST --outputs "$SUB" --limit-instances 4 --device cuda:1 --worker-logs "$W/worker_logs/subset" \
    --scores "$W/scores_test_subset.json" --raw "$W/raw_test_subset.json" > "$W/logs/test_subset.log" 2>&1
  log "gpu1: subset rc=$?"
) &
GPU1_PID=$!

# ---------------------------------------------------------------- GPU 0
log "gpu0: solo reference, hidden test"
ls outputs/erasure_probes
bash scripts/evaluate_test.sh > "$W/logs/test_reference.log" 2>&1
log "gpu0: solo reference rc=$?"
cp scoring/scores_test.json "$RES/scores_test_reference.json" 2>/dev/null
cp scoring/evaluation_raw_test.json "$W/raw_test_reference.json" 2>/dev/null

log "gpu0: reference, train"
bash scripts/evaluate.sh > "$W/logs/train_reference.log" 2>&1
log "gpu0: train reference rc=$?"
cp scoring/evaluation_raw_train.json "$W/raw_train_reference.json" 2>/dev/null

log "gpu0: variants, train"
python3 $TRAIN --outputs "$VAR" --device cuda:0 --worker-logs "$W/worker_logs/train_variants" \
  --methods cg_noise_lowscale_probe ddim_eta0_probe ddim1_probe \
  --scores "$W/scores_train_variants.json" --raw "$W/raw_train_variants.json" > "$W/logs/train_variants.log" 2>&1
log "gpu0: train variants rc=$?"

log "gpu0: test, classifier-guided probe at the released scales"
python3 $TEST --outputs "$VAR" --methods cg_noise_probe --device cuda:0 --worker-logs "$W/worker_logs/test_cg" \
  --scores "$W/scores_test_cg.json" --raw "$W/raw_test_cg.json" > "$W/logs/test_cg.log" 2>&1
log "gpu0: test cg rc=$?"

wait $GPU1_PID
log "all runs finished"
python3 $H/analyze.py > "$W/logs/analyze.log" 2>&1; log "analyze rc=$?"
for f in "$W"/logs/*.log; do tail -60 "$f" > "$RES/$(basename "$f" .log)_tail.log"; done
cp "$W"/scores_*.json "$RES/" 2>/dev/null
python3 validate.py > "$RES/validate.log" 2>&1; log "validate rc=$?"
exit 0
