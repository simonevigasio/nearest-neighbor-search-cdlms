#!/usr/bin/env bash
#SBATCH --job-name=elf-rank-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Lightweight stages without a GPU: merge (reference statistics, whitening) and report.
#   sbatch hpc/aau/run_cpu.sbatch PROJECT_DIR IMAGE CONFIG --stage report
set -euo pipefail
project_dir="${1:?Pass the absolute project directory}"
image_path="${2:?Pass the absolute path to the image}"
config_path="${3:?Pass the configuration path relative to the project root}"
shift 3
singularity exec --bind "$project_dir:/work" --pwd /work "$image_path" \
  env HF_HOME=/work/cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" \
      ${SLURM_ARRAY_TASK_ID:+SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID} \
  python -u scripts/run_experiment.py --config "$config_path" "$@"
