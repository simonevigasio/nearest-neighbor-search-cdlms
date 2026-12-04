#!/usr/bin/env bash
# Stage code, checkpoint, encoders and data ONCE at pinned revisions into the shared project
# directory (needs internet: run on the front end; it only downloads, ~2 GB).
#   bash hpc/aau/stage_assets.sh
set -euo pipefail
cd "${ELF_PROJECT_DIR:-$(pwd)}"
ELF_SIF=${ELF_SIF:-$PWD/containers/elf-gpu.sif}
mkdir -p logs runs results manifests cache/huggingface
singularity exec --bind "$PWD:/work" --pwd /work "$ELF_SIF" \
  env HF_HOME=/work/cache/huggingface PYTHONNOUSERSITE=1 \
  python scripts/stage_assets.py
du -sh cache/huggingface .deps/elf-pytorch
