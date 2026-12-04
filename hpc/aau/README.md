# AAU AI Cloud runbook (SSH + Slurm + Singularity)

> **Status: cluster execution unverified.** The scripts here were written for AAU AI Cloud but
> never submitted: the environment that produced them had no authenticated AAU session (the SSH
> gateway requires interactive authentication). Every Python entry point they call was run
> locally on CPU (`configs/local-smoke.yaml`, `configs/pilot.yaml`); the Slurm/Singularity layer
> was not. Check partitions, wall-time limits and the image on first use.

Paths below assume the repo is at `$HOME/elf-rank`; the submit scripts default `ELF_PROJECT_DIR` to the repo they live in, whatever its name. A group directory under `/home/project/...`
works the same way: export `ELF_PROJECT_DIR` to it.

## 0. Data classification

The only dataset is the public XSum validation split (`embedded-language-flows/xsum_validation_t5`,
BBC news articles that were already published), plus public model weights. It contains no personal
or confidential data, so it falls under AI Cloud's level-1 (public) data rule. Re-check this if you
add other data.

## 1. Connect and copy the project

```bash
# From the AAU network, or via VPN / the SSH gateway (sshgw.aau.dk as ProxyJump):
ssh -l YOUR_AAU_EMAIL ai-fe02.srv.aau.dk
# from your machine: copy the code (no runs/, caches or venvs)
rsync -av --exclude runs --exclude cache --exclude .venv --exclude .deps --exclude logs \
  ./ YOUR_AAU_EMAIL@ai-fe02.srv.aau.dk:elf-rank/
```

Use the front end only for editing, file transfer, staging downloads, and `sbatch`/`squeue`.
Every model load, forward pass, optimization and aggregation runs inside a Slurm job.

## 2. Image (pinned)

Option A, recommended: build the recipe `hpc/aau/elf-gpu.def`. It is based on
`pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` with the pins of the official ELF PyTorch branch:
`transformers<4.45` (4.46 changed T5's handling of 3-D encoder masks, which ELF's prompt-only
encoding relies on) and `numpy<2`.

```bash
cd $HOME/elf-rank
srun --mem=64G --cpus-per-task=4 --time=01:00:00 bash hpc/aau/build_image.sh
cat manifests/container.json        # SHA-256 digest + torch/CUDA/transformers versions
```

Option B: use an image from `ls /home/container` (e.g. a PyTorch `.sif`) and install the same pins
in a venv. If you do, record the image path and `sha256sum` in `manifests/container.json`
yourself. V100 nodes (compute capability 7.0) are too old for some recent PyTorch images. If you
see `no kernel image is available`, add `--exclude=<node>` or pick an older image.

## 3. Stage assets once (compute node, needs internet)

`singularity` is not installed on the front end, so run this through `srun` like the build
(compute nodes have internet access; no GPU needed):

```bash
cd $HOME/elf-rank
srun --mem=16G --cpus-per-task=4 --time=01:00:00 bash hpc/aau/stage_assets.sh
cat manifests/assets.json          # resolved local paths + SHA-256 of checkpoint, data, encoders
```

This stages:

| asset | pinned revision | local path |
|---|---|---|
| official ELF code, `pytorch_elf` branch | `b29d8833609e9ab7f67cd9da39435ac5cea04837` | `.deps/elf-pytorch` |
| ELF-B-XSum checkpoint (`checkpoint_39800`, EMA) | `embedded-language-flows/ELF-B-xsum-torch@aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1` | `cache/huggingface` |
| XSum validation (pre-tokenized) | `embedded-language-flows/xsum_validation_t5@b0b4f5de92434d308eceeb9e38fd3f8d7d2b6a9e` | `cache/huggingface` |
| T5-small encoder + tokenizer | `google-t5/t5-small@df1b051c49625cf57a3d0d8d3863ed4d13564fe4` | `cache/huggingface` |
| T5-base encoder + tokenizer | `google-t5/t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1` | `cache/huggingface` |

Jobs run with `HF_HUB_OFFLINE=1` and resolve exactly these revisions from `cache/huggingface`.
To use copies elsewhere, set explicit paths in a config's `assets:` section (`elf_src`,
`xsum_checkpoint`, `xsum_validation`, `t5_small`, `t5_base`).

Storage: assets take about 2.3 GB. A pilot run directory takes about 13 GB, mostly centroids and
nested centroids for all 13 states; set `retrieval.nested_layers: [12]` to shrink it. The
replication config keeps nested centroids for the final state only. The jobs write only to the
shared project directory, and every shard is renamed into place atomically. Archive
`runs/<name>/report` and the manifests off the cluster when done, e.g.
`rsync -av ai-fe02.srv.aau.dk:elf-rank/runs/pilot/report ./`.

## 4. Smoke test, then the pilot

```bash
ELF_PROJECT_DIR="$HOME/elf-rank"
ELF_SIF="$ELF_PROJECT_DIR/containers/elf-gpu.sif"
cd "$ELF_PROJECT_DIR"
mkdir -p logs runs results manifests cache/huggingface
sinfo -s                                         # live partitions and time limits
smoke_job=$(sbatch --parsable --time=00:15:00 hpc/aau/run_gpu.sbatch \
  "$ELF_PROJECT_DIR" "$ELF_SIF" configs/aau-smoke.yaml)
pilot_job=$(sbatch --parsable --dependency="afterok:${smoke_job%%;*}" \
  hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" configs/pilot-aau.yaml)
printf 'Smoke %s | pilot %s\n' "$smoke_job" "$pilot_job"
squeue --me
```

`bash hpc/aau/submit_pilot.sh` does the same. Add `PARTITION=<name>` to pass `--partition`.

- `configs/aau-smoke.yaml` uses the base prompt plus one mutation, 2 reference and 2 test seeds,
  and all arms. It logs `nvidia-smi` and asserts that CUDA actually executes. It checks the float64
  input ranks (A = 128, B = 768), the parameter coverage of the checkpoint, the official masked T5
  encoding (float64), the official `restore_cond` input, the official sampler output against the
  hooked forward (C), the hooks (13 states; final layer from the hook = model output), and that
  layer-0 generated rows are identical across prompts. It also takes one rival-noise gradient
  step. If any check fails, the job exits with status 1 and the pilot never starts
  (`afterok`). Results are in `runs/aau-smoke/checks.json`.
- `configs/pilot-aau.yaml` is the same experiment as `configs/pilot.yaml` (same config hash) but
  requires a GPU. It runs 129 candidates × (16 + 16) seeds × 4 models = 16,512 forwards
  (12,384 for A, B and C, plus the C_random control), followed by the rival-noise optimization
  and the report. The job runs stage by stage and skips finished shards, so after a timeout just
  resubmit the same command. If the GPU runs out of memory, lower `execution.microbatch`. That
  setting does not change examples, rows or seeds, and it is not part of the config hash.

## 5. Monitor

```bash
squeue --me
tail -f logs/elf-rank-<jobid>.out
bash hpc/aau/status.sh runs/pilot <jobid>        # shards done/missing + sacct (State, ExitCode, Elapsed, AllocTRES, MaxRSS)
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS
```

Each shard's `meta.json` records seconds, examples per second, peak GPU memory
(`gpu_peak_allocated_gib`; this is separate from host `MaxRSS`), the Slurm job/array IDs, the
host, and the config hash. `runs/<name>/report/results.json → resources` adds them up into
throughput, GPU-hours, peak memory, storage, and the number of rival restarts and steps.

## 6. Replication: dependent Slurm arrays (5 passages × 5 initialization pairs)

```bash
bash hpc/aau/submit_replication.sh prepare          # prepare + checks (1 short GPU job)
# when it has finished successfully:
CONC=2 bash hpc/aau/submit_replication.sh arrays    # ref -> merge -> test, rival, report
```

- `runs/replication/manifest.json` is deterministic. It maps every array index of every stage to
  (passage, unit = arm and initialization, split, candidate range). Model seeds (A/B backbone
  `1000+j`, U/V `2000+2j`/`2001+2j`, C_random `3000+j`) and noise seeds (reference `10000000+i`,
  test `20000000+i`, rival starts `30000000+i`) come from the config. A resubmitted shard therefore
  rebuilds exactly the same weights and noise. A/B pairing is preserved because both arms of a pair
  come from the same init index.
- **ref** shards (GPU) write per-candidate centroid sums, nested centroids and within-prompt
  second moments. **merge** (CPU) checks that every candidate occurs in exactly one shard with
  exactly N_ref seeds, then freezes the centroids and the OAS-regularized whitening, using
  reference data only. **test** shards (GPU) score every held-out query exactly against all K
  frozen centroids, including candidates stored by other shards (streamed in chunks for large K).
  **report** (CPU) checks that every (candidate, test seed) occurs exactly once.
- Concurrency starts at 2 (`%2`). AAU documents a default ceiling of 12 simultaneous jobs/GPUs
  per user. Check your quota before raising `CONC`. GPU stages request one GPU; merge and report
  run with `run_cpu.sbatch`. Set `CPU_PARTITION=<name>` to place them on a CPU partition.
- **Resume:** `bash hpc/aau/status.sh runs/replication` lists missing indices per stage. Resubmit
  just those with the same script and the stage flag, e.g.
  `sbatch --array=3,17 --output='logs/%x-%A_%a.out' hpc/aau/run_gpu.sbatch "$ELF_PROJECT_DIR" "$ELF_SIF" configs/replication.yaml --stage ref`.
  Finished shards exit immediately. A shard counts as done only if its `meta.json` carries the
  current config hash and all of its files exist. Writes go to a temporary directory that is
  renamed into place, so a killed job never leaves a half-written shard. If a dependency chain
  broke (`DependencyNeverSatisfied`), cancel it, resubmit the missing ref shards, then rerun
  `submit_replication.sh arrays`.
- Job IDs are appended to `manifests/slurm_jobs.log`.

## 7. Exhaustive mode

`configs/exhaustive.yaml` enumerates every allowed token (V = 31,997) at the listed positions,
keeps the final state only, and streams exact nearest-centroid scores in chunks. Full coverage
(all editable positions) is far beyond any allocation: see `exhaustive_estimate` in the pilot's
`results.json` and the main README. Set `candidates.positions` to editable positions of the
pilot passage before preparing it.
