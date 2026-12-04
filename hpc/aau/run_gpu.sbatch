#!/usr/bin/env bash
#SBATCH --job-name=elf-rank
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Usage (from the project root):
#   sbatch hpc/aau/run_gpu.sbatch PROJECT_DIR IMAGE CONFIG [extra run_experiment.py args...]
# Extra args select a stage, e.g. "--stage ref"; inside an array job the task index is taken
# from $SLURM_ARRAY_TASK_ID automatically (logs then go to logs/%x-%A_%a.*: pass
# --output/--error on the sbatch command line, see submit_replication.sh).

set -euo pipefail
project_dir="${1:?Pass the absolute project directory}"
image_path="${2:?Pass the absolute path to the GPU image}"
config_path="${3:?Pass the configuration path relative to the project root}"
shift 3
test -r "$image_path"
test -r "$project_dir/$config_path"
echo "=== $(date) job ${SLURM_JOB_ID:-} array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
singularity exec --nv --bind "$project_dir:/work" --pwd /work "$image_path" \
  env HF_HOME=/work/cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
      ${SLURM_ARRAY_TASK_ID:+SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID} \
  python -u scripts/run_experiment.py --config "$config_path" "$@"
echo "=== $(date) finished"
