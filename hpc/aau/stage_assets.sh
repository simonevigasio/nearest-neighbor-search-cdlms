#!/usr/bin/env bash
# Stage code, checkpoint, encoders and data ONCE at pinned revisions into the shared project
# directory (needs internet; it only downloads, ~2 GB). The front end has no `singularity`, so run
# it on a compute node (they have internet too):
#   srun --mem=16G --cpus-per-task=4 --time=01:00:00 bash hpc/aau/stage_assets.sh
set -euo pipefail
cd "${ELF_PROJECT_DIR:-$(pwd)}"
ELF_SIF=${ELF_SIF:-$PWD/containers/elf-gpu.sif}
mkdir -p logs runs results manifests cache/huggingface
# The image has no `git`, so the official ELF code is checked out here on the host, at the commit
# pinned in elfrank/assets.py (ELF_GIT_URL / ELF_BRANCH / ELF_COMMIT). scripts/stage_assets.py then
# finds the checkout and only verifies its commit.
elf_dir=.deps/elf-pytorch
elf_url=https://github.com/lillian039/ELF.git
elf_branch=pytorch_elf
elf_commit=b29d8833609e9ab7f67cd9da39435ac5cea04837
if [ ! -e "$elf_dir/.git" ]; then
  command -v git >/dev/null || { echo "git not found on $(hostname): run this script where git exists, or clone $elf_url into $elf_dir at $elf_commit first" >&2; exit 1; }
  rm -rf "$elf_dir"
  git clone --no-checkout "$elf_url" "$elf_dir"
  git -C "$elf_dir" cat-file -e "${elf_commit}^{commit}" 2>/dev/null || git -C "$elf_dir" fetch origin "$elf_branch"
  git -C "$elf_dir" checkout --detach "$elf_commit"
fi
singularity exec --bind "$PWD:/work" --pwd /work "$ELF_SIF" \
  env HF_HOME=/work/cache/huggingface PYTHONNOUSERSITE=1 \
  python scripts/stage_assets.py
du -sh cache/huggingface .deps/elf-pytorch
