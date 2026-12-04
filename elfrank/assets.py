"""Pinned external assets: official ELF code, the ELF-B-XSum checkpoint, T5 encoders, XSum data.

Every asset is identified by repository + immutable revision. A config may point to local
copies (``assets:`` section); otherwise the pinned revision is resolved through the Hugging
Face cache (offline if ``HF_HUB_OFFLINE=1``).
"""

from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

# Official ELF implementation, PyTorch branch (the JAX main branch targets TPUs).
ELF_GIT_URL = "https://github.com/lillian039/ELF.git"
ELF_BRANCH = "pytorch_elf"
ELF_COMMIT = "b29d8833609e9ab7f67cd9da39435ac5cea04837"
DEFAULT_ELF_SRC = ROOT / ".deps" / "elf-pytorch"

# Released conditional checkpoint (PyTorch export published by the ELF authors).
XSUM_CKPT = dict(repo="embedded-language-flows/ELF-B-xsum-torch",
                 revision="aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1",
                 filename="checkpoint_39800", config="config.yml")
XSUM_DATA = dict(repo="embedded-language-flows/xsum_validation_t5",
                 revision="b0b4f5de92434d308eceeb9e38fd3f8d7d2b6a9e",
                 filename="data-00000-of-00001.arrow")
T5 = {
    "t5-small": dict(repo="google-t5/t5-small", revision="df1b051c49625cf57a3d0d8d3863ed4d13564fe4"),
    "t5-base": dict(repo="google-t5/t5-base", revision="a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"),
}
T5_FILES = ["config.json", "model.safetensors", "spiece.model", "tokenizer.json", "tokenizer_config.json"]

# Released XSum configuration (train_xsum_ELF-B.yml / checkpoint config.yml), used for every arm.
XSUM_CONVENTION = dict(max_length=1088, max_input_length=1024, pad_token="eos", latent_mean=0.0,
                       latent_std=0.2, denoiser_noise_scale=2.0, t_eps=0.05, self_cond_prob=0.5,
                       num_time_tokens=4, num_self_cond_cfg_tokens=4, num_model_mode_tokens=4,
                       bottleneck_dim=128, encoder_model_name="t5-small")


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def resolve(cfg_assets: dict) -> dict:
    """Return local paths of all assets (downloading pinned revisions unless offline)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    a = dict(cfg_assets or {})
    kw = dict(local_files_only=_offline())
    out = {}
    out["elf_src"] = Path(a.get("elf_src") or DEFAULT_ELF_SRC).expanduser().resolve()
    if a.get("xsum_checkpoint"):
        out["xsum_checkpoint"] = Path(a["xsum_checkpoint"]).expanduser().resolve()
        out["xsum_checkpoint_config"] = out["xsum_checkpoint"].parent / XSUM_CKPT["config"]
    else:
        out["xsum_checkpoint"] = Path(hf_hub_download(XSUM_CKPT["repo"], XSUM_CKPT["filename"],
                                                      revision=XSUM_CKPT["revision"], **kw))
        out["xsum_checkpoint_config"] = Path(hf_hub_download(XSUM_CKPT["repo"], XSUM_CKPT["config"],
                                                             revision=XSUM_CKPT["revision"], **kw))
    if a.get("xsum_validation"):
        out["xsum_validation"] = Path(a["xsum_validation"]).expanduser().resolve()
    else:
        out["xsum_validation"] = Path(hf_hub_download(XSUM_DATA["repo"], XSUM_DATA["filename"],
                                                      revision=XSUM_DATA["revision"], repo_type="dataset",
                                                      **kw)).parent
    for name, spec in T5.items():
        key = name.replace("-", "_")
        if a.get(key):
            out[key] = Path(a[key]).expanduser().resolve()
        else:
            out[key] = Path(snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=T5_FILES,
                                              **kw))
    return out


def elf_commit(src: Path) -> str | None:
    """HEAD commit of a checkout. Reads .git directly first: the GPU image has no `git` binary."""
    git_dir = Path(src) / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            ref_file = git_dir / ref
            if ref_file.is_file():
                head = ref_file.read_text().strip()
            else:
                packed = (git_dir / "packed-refs").read_text().splitlines()
                head = next(line.split()[0] for line in packed if line.endswith(" " + ref))
        if len(head) == 40 and all(c in "0123456789abcdef" for c in head):
            return head
    except (OSError, StopIteration):
        pass
    try:
        return subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def import_elf(src: Path, require_commit: bool = True):
    """Import the official (unmodified) ELF modules from a checkout at ELF_COMMIT."""
    src = Path(src)
    if not (src / "src" / "modules" / "model.py").is_file():
        raise FileNotFoundError(f"official ELF checkout not found at {src}; run scripts/stage_assets.py")
    head = elf_commit(src)
    if require_commit and head is not None and head != ELF_COMMIT:
        raise RuntimeError(f"ELF checkout {src} is at {head}, expected {ELF_COMMIT}")
    if str(src / "src") not in sys.path:
        sys.path.insert(0, str(src / "src"))
    model = importlib.import_module("modules.model")
    sampling = importlib.import_module("utils.sampling_utils")
    encoder_utils = importlib.import_module("utils.encoder_utils")
    return dict(model=model, sampling=sampling, encoder_utils=encoder_utils, commit=head)


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def load_t5_encoder(path: Path, device):
    from transformers import T5EncoderModel
    enc = T5EncoderModel.from_pretrained(str(path), use_safetensors=True)
    return enc.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def load_xsum_checkpoint(path: Path) -> tuple[dict, int | None, str]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    key = "ema_params1" if payload.get("ema_params1") is not None else "params"
    return payload[key], payload.get("step"), key


def load_xsum_validation(path: Path):
    """Read the pre-tokenized XSum validation split (Arrow stream written by `datasets`)."""
    import pyarrow as pa
    f = Path(path)
    if f.is_dir():
        f = f / XSUM_DATA["filename"]
    with pa.memory_map(str(f)) as src:
        table = pa.ipc.open_stream(src).read_all()
    return table


def cond_ids(table, row: int, max_input_length: int) -> np.ndarray:
    """Checkpoint convention (data_utils.get_dataloader): condition ids truncated to max_input_length."""
    ids = np.asarray(table.column("condition_input_ids")[row].as_py(), dtype=np.int64)
    return ids[:max_input_length]
