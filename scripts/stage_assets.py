#!/usr/bin/env python
"""Stage every asset once, at pinned revisions (run on a node with internet, e.g. the AAU front end).

  python scripts/stage_assets.py                       # ELF code -> .deps/elf-pytorch, HF assets -> $HF_HOME
  python scripts/stage_assets.py --elf-source /path/to/local/ELF/clone

Writes manifests/assets.json with resolved paths and SHA-256 digests.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from elfrank import assets  # noqa: E402


def stage_elf(source: str, dest: Path) -> str:
    if dest.exists():
        head = assets.elf_commit(dest)
        if head != assets.ELF_COMMIT:
            raise SystemExit(f"{dest} is at {head}, expected {assets.ELF_COMMIT}")
        return head
    subprocess.run(["git", "clone", "--no-checkout", source, str(dest)], check=True)
    have = subprocess.run(["git", "-C", str(dest), "cat-file", "-e", f"{assets.ELF_COMMIT}^{{commit}}"]).returncode == 0
    if not have:
        subprocess.run(["git", "-C", str(dest), "fetch", "origin", assets.ELF_BRANCH], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", assets.ELF_COMMIT], check=True)
    return assets.elf_commit(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elf-source", default=assets.ELF_GIT_URL)
    ap.add_argument("--no-digests", action="store_true")
    args = ap.parse_args()
    head = stage_elf(args.elf_source, assets.DEFAULT_ELF_SRC)
    paths = assets.resolve({})
    out = dict(elf_commit=head, paths={k: str(v) for k, v in paths.items()},
               revisions=dict(xsum_checkpoint=assets.XSUM_CKPT, xsum_data=assets.XSUM_DATA, t5=assets.T5))
    if not args.no_digests:
        out["sha256"] = {
            "xsum_checkpoint": assets.sha256(paths["xsum_checkpoint"]),
            "xsum_validation": assets.sha256(paths["xsum_validation"] / assets.XSUM_DATA["filename"]),
            "t5_small_model": assets.sha256(paths["t5_small"] / "model.safetensors"),
            "t5_base_model": assets.sha256(paths["t5_base"] / "model.safetensors"),
        }
    (ROOT / "manifests").mkdir(exist_ok=True)
    (ROOT / "manifests" / "assets.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
