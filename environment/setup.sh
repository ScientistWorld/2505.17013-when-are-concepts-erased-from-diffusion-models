#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch==2.9.1 \
  torchvision==0.24.1 \
  diffusers==0.35.2 \
  transformers==4.57.1 \
  accelerate==1.11.0 \
  safetensors==0.6.2 \
  huggingface-hub==0.36.0 \
  datasets==4.4.1 \
  scikit-learn==1.7.2 \
  pandas==2.3.3 \
  pillow==12.0.0 \
  pyyaml==6.0.3 \
  tqdm==4.67.1
