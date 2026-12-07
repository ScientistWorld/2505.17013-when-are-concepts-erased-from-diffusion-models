#!/bin/bash
# Extra public download used only by the red-team "better" variant (classifier-guided
# noise probe): the authors' released latent classifiers.  Idempotent; run on a node
# with internet before submitting the job.  Everything else comes from scripts/download.sh.
set -euo pipefail
cd /home/user
mkdir -p redteam/_work/downloads/latent_classifiers redteam/_work/backup
for C in airliner church; do
  if [ ! -s "redteam/_work/downloads/latent_classifiers/${C}.pt" ]; then
    curl -L --fail --retry 3 -o "redteam/_work/downloads/latent_classifiers/${C}.pt" \
      "https://huggingface.co/DiffusionConceptErasure/latent-classifier-${C}/resolve/main/${C}.pt"
  fi
done
# Pristine copies the runs restore from (the evaluator's ResNet-50 and the reference artifacts).
bash scripts/download.sh
[ -s redteam/_work/backup/resnet50-11ad3fa6.pth ] || \
  cp data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth redteam/_work/backup/
[ -d redteam/_work/backup/reference_outputs ] || cp -a outputs/erasure_probes redteam/_work/backup/reference_outputs
mkdir -p redteam/_work/backup/scoring
for F in scores_test.json evaluation_raw_test.json; do
  [ -s "redteam/_work/backup/scoring/$F" ] || git show "HEAD:scoring/$F" > "redteam/_work/backup/scoring/$F"
done
