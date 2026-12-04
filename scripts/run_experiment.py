#!/usr/bin/env python
"""Entry point. Examples:

  python scripts/run_experiment.py --config configs/pilot.yaml                 # everything, resumable
  python scripts/run_experiment.py --config configs/replication.yaml --stage prepare
  python scripts/run_experiment.py --config configs/replication.yaml --stage ref --task-index 3
  python scripts/run_experiment.py --config configs/replication.yaml --status
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elfrank import report  # noqa: E402
from elfrank.checks import run_checks  # noqa: E402
from elfrank.pipeline import Experiment, _json  # noqa: E402

STAGES = ("all", "checks", "prepare", "ref", "merge", "test", "rival", "report")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=STAGES)
    ap.add_argument("--task-index", type=int, default=None,
                    help="index into the stage's task list (defaults to $SLURM_ARRAY_TASK_ID if set)")
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--status", action="store_true", help="print completed/missing shards and exit")
    ap.add_argument("--count", action="store_true", help="print the number of tasks of --stage and exit")
    args = ap.parse_args()
    exp = Experiment(args.config, args.run_root)
    if args.status:
        print(json.dumps(exp.status(), indent=1))
        return
    if args.count:
        print(len(exp.manifest()["tasks"][args.stage]))
        return
    import os
    idx = args.task_index
    if idx is None and args.stage in ("ref", "merge", "test", "rival") and "SLURM_ARRAY_TASK_ID" in os.environ:
        idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    print(f"run {exp.name} | config hash {exp.config_hash} | device {exp.device} | stage {args.stage}", flush=True)
    if args.stage in ("all", "prepare", "checks"):
        exp.prepare()
    if args.stage in ("all", "checks"):
        strict = bool(exp.cfg.get("strict_checks", True))
        res = run_checks(exp, strict=False)
        _json(res, exp.run_dir / "checks.json")
        print("checks:", "PASSED" if res["passed"] else f"FAILED {res['failures']}", flush=True)
        if strict and not res["passed"]:
            raise SystemExit(1)
        if exp.cfg.get("checks_only"):
            return
    if args.stage == "all":
        exp.run_all(report_fn=report.write)
    elif args.stage in ("ref", "merge", "test", "rival"):
        exp.run_stage(args.stage, idx)
    elif args.stage == "report":
        report.write(exp)


if __name__ == "__main__":
    main()
