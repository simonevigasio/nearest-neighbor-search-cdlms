#!/usr/bin/env bash
# Smoke test, then the pilot (single GPU job; resumable: resubmitting skips finished shards).
set -euo pipefail
ELF_PROJECT_DIR="${ELF_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # default: this repo
ELF_SIF="${ELF_SIF:-$ELF_PROJECT_DIR/containers/elf-gpu.sif}"
cd "$ELF_PROJECT_DIR"
mkdir -p logs runs results manifests cache/huggingface
sinfo -s
smoke_job=$(sbatch --parsable --time=00:15:00 ${PARTITION:+--partition=$PARTITION} hpc/aau/run_gpu.sbatch \
  "$ELF_PROJECT_DIR" "$ELF_SIF" configs/aau-smoke.yaml)
pilot_job=$(sbatch --parsable --dependency="afterok:${smoke_job%%;*}" ${PARTITION:+--partition=$PARTITION} \
  hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" configs/pilot-aau.yaml)
printf 'Smoke %s | pilot %s\n' "$smoke_job" "$pilot_job"
printf '%s smoke=%s pilot=%s\n' "$(date -Is)" "$smoke_job" "$pilot_job" >> manifests/slurm_jobs.log
squeue --me
