#!/usr/bin/env bash
# Build the pinned GPU image and record its digest. Building needs --fakeroot (or build it on a
# machine where you are root and copy the .sif). Alternative without building: pick an image from
# /home/container (see README) and install the same pins into a venv bound into the container.
#   srun --mem=64G --cpus-per-task=4 --time=01:00:00 bash hpc/aau/build_image.sh
# The build unpacks the base image into a temporary sandbox and then squashes it into the .sif.
# On the compute nodes /tmp can be memory-backed and counts against the job's --mem, which got
# the squashfs step OOM-killed at 16G, so the sandbox goes to the project directory on disk.
set -euo pipefail
cd "${ELF_PROJECT_DIR:-$(pwd)}"
mkdir -p containers manifests
build_tmp="${ELF_BUILD_TMPDIR:-$(pwd)/.build-tmp}"
mkdir -p "$build_tmp"
export SINGULARITY_TMPDIR="$build_tmp" APPTAINER_TMPDIR="$build_tmp"
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$build_tmp/cache}" APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$build_tmp/cache}"
trap 'rm -rf "$build_tmp"' EXIT
singularity build --fakeroot containers/elf-gpu.sif hpc/aau/elf-gpu.def
sha=$(sha256sum containers/elf-gpu.sif | cut -d' ' -f1)
versions=$(singularity exec containers/elf-gpu.sif python -c \
  "import torch,transformers,numpy;print(torch.__version__, torch.version.cuda, transformers.__version__, numpy.__version__)")
printf '{"image": "containers/elf-gpu.sif", "sha256": "%s", "recipe": "hpc/aau/elf-gpu.def", "versions": "%s", "built": "%s"}\n' \
  "$sha" "$versions" "$(date -Is)" > manifests/container.json
cat manifests/container.json
