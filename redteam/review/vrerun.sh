#!/bin/bash
# Review rerun on 2 GPUs, from a copy of the final code (released erased SD-1.4 models bound read-only).
cd /home/user; export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
# 1. the hidden test runs the stored reference probe (outputs/erasure_probes/noise_probe) on every model
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. the paper's classifier-guided probe and the review probe (the reference probe with CFG 12 instead of 7.5)
O=/home/user/vouts; mkdir -p $O/cg_noise_probe $O/vprobe_noise_cfg12
cp method/probes/cg_noise_probe.py $O/cg_noise_probe/probe.py; cp redteam/review/vprobe_noise_cfg12.py $O/vprobe_noise_cfg12/probe.py
bash scripts/evaluate_test.sh $O && cp scoring/scores_test.json redteam/review/vvariants_test.json
