#!/usr/bin/env bash
# Replication (5 passages x 5 initialization pairs) as dependent Slurm array stages.
#   phase 1:  bash hpc/aau/submit_replication.sh prepare     (prepare + structural checks, 1 GPU job)
#   phase 2:  bash hpc/aau/submit_replication.sh arrays      (after phase 1 succeeded)
# Every shard is atomic and validated (config hash, files); resubmitting phase 2 reruns only
# missing or invalid shards (finished ones exit immediately).
set -euo pipefail
ELF_PROJECT_DIR="${ELF_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # default: this repo
ELF_SIF="${ELF_SIF:-$ELF_PROJECT_DIR/containers/elf-gpu.sif}"
CONFIG="${CONFIG:-configs/replication.yaml}"
CONC="${CONC:-2}"                      # simultaneous array tasks; raise after checking quota
P="${PARTITION:+--partition=$PARTITION}"
CPU_P="${CPU_PARTITION:+--partition=$CPU_PARTITION}"
cd "$ELF_PROJECT_DIR"
mkdir -p logs manifests
name=$(python3 -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['name'])" 2>/dev/null || \
       grep -m1 '^name:' "$CONFIG" | awk '{print $2}')
count() { python3 -c "import json;print(len(json.load(open('runs/$name/manifest.json'))['tasks']['$1']))"; }
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a manifests/slurm_jobs.log; }

case "${1:?prepare|arrays}" in
prepare)
  j=$(sbatch --parsable --time=00:30:00 $P hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage checks)
  log "replication prepare+checks job=$j"
  ;;
arrays)
  test -f "runs/$name/manifest.json" || { echo "run phase 1 first"; exit 1; }
  nref=$(count ref); nmerge=$(count merge); ntest=$(count test); nrival=$(count rival)
  arr() { echo "--array=0-$(($1 - 1))%$CONC"; }
  ao=(--output="logs/%x-%A_%a.out" --error="logs/%x-%A_%a.err")
  ref=$(sbatch --parsable $P "${ao[@]}" --job-name=elf-ref $(arr "$nref") --time=01:00:00 \
        hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage ref)
  merge=$(sbatch --parsable $CPU_P "${ao[@]}" --job-name=elf-merge --dependency="afterok:$ref" $(arr "$nmerge") \
        hpc/aau/run_cpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage merge)
  test_=$(sbatch --parsable $P "${ao[@]}" --job-name=elf-test --dependency="afterok:$merge" $(arr "$ntest") \
        --time=01:00:00 hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage test)
  rival=$(sbatch --parsable $P "${ao[@]}" --job-name=elf-rival $(arr "$nrival") --time=04:00:00 \
        hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage rival)
  report=$(sbatch --parsable $CPU_P --job-name=elf-report --dependency="afterok:$test_:$rival" \
        hpc/aau/run_cpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" "$CONFIG" --stage report)
  log "replication ref=$ref($nref) merge=$merge($nmerge) test=$test_($ntest) rival=$rival($nrival) report=$report"
  squeue --me
  ;;
*) echo "usage: $0 prepare|arrays"; exit 2 ;;
esac
