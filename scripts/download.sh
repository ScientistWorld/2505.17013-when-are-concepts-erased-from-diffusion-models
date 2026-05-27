#!/bin/bash
# Estimated download size: about 12.3 GB.
# Estimated disk usage after extraction: about 12.3 GB.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/models/DiffusionConceptErasure
mkdir -p data/downloads/models/openai
mkdir -p data/downloads/models/torch/hub/checkpoints

for CONCEPT in airliner church; do
  if [ ! -e "data/downloads/models/DiffusionConceptErasure/uce_${CONCEPT}/model_index.json" ]; then
    uvx --from 'huggingface_hub[cli]' hf download "DiffusionConceptErasure/uce_${CONCEPT}" \
      --local-dir "data/downloads/models/DiffusionConceptErasure/uce_${CONCEPT}"
  fi
done

if [ ! -e data/downloads/models/openai/clip-vit-base-patch32/config.json ]; then
  uvx --from 'huggingface_hub[cli]' hf download openai/clip-vit-base-patch32 \
    --local-dir data/downloads/models/openai/clip-vit-base-patch32
fi

if [ ! -e data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth ]; then
  curl -L --fail --retry 3 \
    -o data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth \
    https://download.pytorch.org/models/resnet50-11ad3fa6.pth
fi
