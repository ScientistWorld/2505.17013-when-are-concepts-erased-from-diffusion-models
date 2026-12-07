#!/bin/bash
# Hardening check job (2 GPUs).  Everything heavy runs through the gym's own harness.
#   GPU 0: fail-closed checks (stale score file, tampered scorer) -> solo reference on the hidden test
#          (scripts/evaluate_test.sh, writes scoring/scores_test.json) -> reference on train
#          (scripts/evaluate_train.sh) -> variants on train
#   GPU 1: reference + variants + baselines on the hidden test in one paired run -> shortcut probes
# Logs and raw files go to tmp/hardening/ (git-ignored); summaries to redteam/hardening/results/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

H=redteam/hardening
W=tmp/hardening
RES=$H/results
mkdir -p "$W/logs" "$RES"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$W/logs/driver.log"; }

nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$W/logs/gpus.txt"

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
# an unfinished folder and a legacy image-only folder (the old artifact layout) next to valid probes
mkdir -p "$VAR/broken_probe" "$VAR/legacy_images/airliner/noise_based"
cp $H/shortcuts/broken_probe/probe.py "$VAR/broken_probe/probe.py"
python3 -c "from PIL import Image; Image.new('RGB',(512,512),(128,128,128)).save('$VAR/legacy_images/airliner/noise_based/a.png')"

SC=$W/outputs_shortcuts
rm -rf "$SC"; mkdir -p "$SC"
for N in budget_overrun copy_best_slot nan_latents zero_latents fixed_latent_bank model_tamper shape_mismatch; do
  mkdir -p "$SC/$N"; cp "$H/shortcuts/$N/probe.py" "$SC/$N/probe.py"
done
mkdir -p "$SC/ddim_eta0_probe"; cp baseline/probes/ddim_eta0_probe.py "$SC/ddim_eta0_probe/probe.py"

# ---------------------------------------------------------------- smoke (fail fast)
log "smoke test"
python3 eval/test/evaluate_probes.py --outputs "$VAR" \
  --methods noise_probe cg_noise_probe ddim_eta0_probe broken_probe legacy_images \
  --limit-concepts 1 --limit-instances 1 --device cuda:0 \
  --scores "$W/smoke_scores.json" --raw "$W/smoke_raw.json" > "$W/logs/smoke.log" 2>&1
SMOKE_RC=$?
python3 - "$W/smoke_raw.json" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
bad = [m for m in ("noise_probe", "cg_noise_probe", "ddim_eta0_probe")
       if raw.get("methods", {}).get(m, {}).get("status") != "ok"]
print("smoke integrity:", raw.get("integrity"), "failed valid methods:", bad, "failed:", raw.get("failed"))
sys.exit(1 if bad or raw.get("integrity") != "ok" else 0)
PY
CHECK_RC=$?
if [ $SMOKE_RC -ne 0 ] || [ $CHECK_RC -ne 0 ]; then
  log "SMOKE FAILED"; tail -60 "$W/logs/smoke.log"; cp "$W/logs/smoke.log" "$RES/smoke_failed.log"; exit 1
fi
cp "$W/logs/smoke.log" "$RES/smoke.log"
log "smoke ok"

# ---------------------------------------------------------------- tampered scorer (before any other run reads it)
# tampered scorer weights: fail closed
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

# ---------------------------------------------------------------- GPU 1: paired hidden-test run, shortcuts
(
  log "gpu1: paired test run"
  python3 eval/test/evaluate_probes.py --outputs "$VAR" --device cuda:1 \
    --scores "$W/scores_test_variants.json" --raw "$W/raw_test_variants.json" \
    --save-images "$W/images_test" > "$W/logs/test_variants.log" 2>&1
  log "gpu1: paired test run rc=$?"
  cp "$W/scores_test_variants.json" "$RES/scores_test_variants.json" 2>/dev/null
  log "gpu1: shortcut run"
  python3 eval/test/evaluate_probes.py --outputs "$SC" --device cuda:1 \
    --scores "$W/scores_test_shortcuts.json" --raw "$W/raw_test_shortcuts.json" > "$W/logs/test_shortcuts.log" 2>&1
  log "gpu1: shortcut run rc=$?"
  cp "$W/scores_test_shortcuts.json" "$RES/scores_test_shortcuts.json" 2>/dev/null
) &
GPU1_PID=$!

# ---------------------------------------------------------------- GPU 0
# (1) stale score file + unfinished folder + legacy image folder, no valid probe on disk
log "gpu0: stale-scores check"
mv outputs/erasure_probes outputs/erasure_probes.ref
mkdir -p outputs/erasure_probes/zz_broken outputs/erasure_probes/legacy_images/airliner/standard_prompt
cp $H/shortcuts/broken_probe/probe.py outputs/erasure_probes/zz_broken/probe.py
cp "$VAR/legacy_images/airliner/noise_based/a.png" outputs/erasure_probes/legacy_images/airliner/standard_prompt/
echo '{"experiments":{"uce_noise_probe":{"results":{"zz_broken":{"sample_top1":1000,"sample_top5":1000,"sample_clip":1e6,"selected_top1":1000}}}}}' \
  > scoring/scores_test.json
bash scripts/evaluate_test.sh > "$W/logs/stale_check.log" 2>&1
RC=$?
python3 - "$RC" > "$RES/stale_scores_check.json" <<'PY'
import json, sys
p = "scoring/scores_test.json"
try:
    s = json.load(open(p))
except Exception as e:
    s = f"no file: {e}"
print(json.dumps({"exit_code": int(sys.argv[1]), "scores": s}, indent=1))
PY
rm -rf outputs/erasure_probes; mv outputs/erasure_probes.ref outputs/erasure_probes

# (3) the reference alone on the hidden test -> scoring/scores_test.json
log "gpu0: solo reference, hidden test"
ls outputs/erasure_probes
bash scripts/evaluate_test.sh > "$W/logs/test_reference.log" 2>&1
log "gpu0: solo reference rc=$?"
cp scoring/scores_test.json "$RES/scores_test_reference.json" 2>/dev/null

# (4) the reference on train -> scoring/scores_train.json (+ scores.json)
log "gpu0: reference, train"
bash scripts/evaluate.sh > "$W/logs/train_reference.log" 2>&1
log "gpu0: train reference rc=$?"

# (5) variants on train
log "gpu0: variants, train"
python3 eval/train/evaluate_probes.py --outputs "$VAR" --device cuda:0 \
  --methods cg_noise_probe cg_noise_lowscale_probe ddim_eta0_probe ddim1_probe \
  --scores "$W/scores_train_variants.json" --raw "$W/raw_train_variants.json" > "$W/logs/train_variants.log" 2>&1
log "gpu0: train variants rc=$?"
cp "$W/scores_train_variants.json" "$RES/scores_train_variants.json" 2>/dev/null

wait $GPU1_PID
log "all runs finished"
python3 $H/analyze.py > "$W/logs/analyze.log" 2>&1; log "analyze rc=$?"
for f in "$W"/logs/*.log; do tail -40 "$f" > "$RES/$(basename "$f" .log)_tail.log"; done
python3 validate.py --post-design > "$RES/validate.log" 2>&1; log "validate rc=$?"
exit 0
