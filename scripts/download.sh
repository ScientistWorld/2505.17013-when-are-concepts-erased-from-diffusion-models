#!/bin/bash
# Fetch every external artifact the gym needs into data/downloads/ (git-ignored).
# Idempotent: each fetch is skipped when its target already exists.
# Estimated download size: about 55 GB (5 UCE + 3 ESD-x + 3 STEREO + 3 GA erased SD-1.4
# pipelines without safety checkers, CLIP ViT-B/32, ResNet-50, the two released latent
# classifiers).  The scored experiments use the airliner / church / garbage_truck models of
# every erasure method; uce_cassette_player and uce_parachute are kept for development only.
#
# The evaluator verifies the SHA-256 of every weight file it loads against the
# hashes pinned in eval/{train,test}/ (they equal the Hugging Face LFS object ids
# and the torchvision checkpoint hash), so a tampered or partial download fails closed.

set -euo pipefail

cd /home/user

MODELS=data/downloads/models
mkdir -p "$MODELS/DiffusionConceptErasure" "$MODELS/openai" "$MODELS/torch/hub/checkpoints"

hf_get() {  # hf_get <repo> <local_dir> [extra hf args...]
  local repo="$1" dir="$2"
  shift 2
  uvx --from 'huggingface_hub[cli]' hf download "$repo" --local-dir "$dir" "$@"
}

# Concept-erased Stable Diffusion v1.4 pipelines released by the paper's authors.
# Unified Concept Editing (UCE) is released for these five object concepts
# (uce_chainsaw and uce_english_springer_spaniel are empty repositories);
# ESD-x and gradient ascent (GA) for all ten objects (the gym uses airliner, church,
# garbage_truck); STEREO for three.  GA is the evaluator's destroyed-concept control.
ERASED="uce_airliner uce_church uce_cassette_player uce_garbage_truck uce_parachute \
        esdx_airliner esdx_church esdx_garbage_truck \
        stereo_airliner stereo_church stereo_garbage_truck \
        ga_airliner ga_church ga_garbage_truck"
for NAME in $ERASED; do
  DIR="$MODELS/DiffusionConceptErasure/$NAME"
  if [ ! -s "$DIR/unet/diffusion_pytorch_model.safetensors" ] || [ ! -s "$DIR/text_encoder/model.safetensors" ] \
     || [ ! -s "$DIR/vae/diffusion_pytorch_model.safetensors" ] || [ ! -e "$DIR/tokenizer/vocab.json" ]; then
    hf_get "DiffusionConceptErasure/$NAME" "$DIR" --exclude "safety_checker/*" --exclude "validation_images/*"
  fi
done

# The authors' released timestep-aware latent classifiers (paper App. D.5); used by the
# classifier-guided probe variant. Only airliner and church are released.
for C in airliner church; do
  DIR="$MODELS/DiffusionConceptErasure/latent-classifier-$C"
  if [ ! -s "$DIR/$C.pt" ]; then
    hf_get "DiffusionConceptErasure/latent-classifier-$C" "$DIR"
  fi
done

# Scoring models (paper App. C.3): CLIP ViT-B/32 and torchvision ResNet-50 (IMAGENET1K_V2).
if [ ! -s "$MODELS/openai/clip-vit-base-patch32/pytorch_model.bin" ]; then
  hf_get openai/clip-vit-base-patch32 "$MODELS/openai/clip-vit-base-patch32" \
    --exclude "flax_model.msgpack" --exclude "tf_model.h5"
fi

if [ ! -s "$MODELS/torch/hub/checkpoints/resnet50-11ad3fa6.pth" ]; then
  curl -L --fail --retry 3 \
    -o "$MODELS/torch/hub/checkpoints/resnet50-11ad3fa6.pth" \
    https://download.pytorch.org/models/resnet50-11ad3fa6.pth
fi
