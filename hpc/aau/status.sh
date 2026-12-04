#!/usr/bin/env bash
# Progress of a run without loading PyTorch: completed / total shards per stage, plus Slurm state.
#   bash hpc/aau/status.sh runs/replication [JOB_ID...]
set -euo pipefail
run="${1:?runs/<name>}"; shift || true
python3 - "$run" <<'PY'
import json, sys, pathlib
run = pathlib.Path(sys.argv[1]); man = json.loads((run / "manifest.json").read_text())
h = man["config_hash"]
def sd(stage, t):
    base = run / ("merged" if stage == "merge" else stage) / f"p{t['passage']}" / t["unit"]
    if stage in ("ref", "test"): return base / f"cand_{t['cand'][0]:08d}_{t['cand'][1]:08d}"
    if stage == "rival": return base / f"pair{t['pair'][0]}-{t['pair'][1]}_layer{t['layer']}"
    return base
for stage, tasks in man["tasks"].items():
    done, missing = 0, []
    for i, t in enumerate(tasks):
        m = sd(stage, t) / "meta.json"
        ok = m.exists() and json.loads(m.read_text()).get("config_hash") == h
        done += ok
        if not ok: missing.append(i)
    print(f"{stage:6s} {done:5d}/{len(tasks):5d} done; missing indices: {missing[:40]}{' ...' if len(missing) > 40 else ''}")
PY
squeue --me || true
for j in "$@"; do sacct -j "$j" --format=JobID,JobName%14,State,ExitCode,Elapsed,AllocTRES%40,MaxRSS || true; done
