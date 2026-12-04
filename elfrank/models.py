"""The model arms.

A  random ELF-B, T5-base (d_e=768), controlled input projection of rank r=128   (matched control)
B  random ELF-B, T5-base (d_e=768), controlled input projection of rank r=768   (main condition)
C  trained ELF-B-XSum, T5-small (d_e=512), released weights                      (trained reference)
C_random  ELF's own random init with C's exact architecture and T5-small         (secondary control)

Row-vector convention (torch Linear computes x @ weight.T):
  generated row input  [sigma*e, 0]  -> sigma*e @ W_Z + b_sc
  bottleneck           -> (.) @ W_b1 @ W_b2 + b_2,   W_Z = self_cond_proj.weight[:, :d_e].T,
                          W_b1 = text_proj.proj1.weight.T,  W_b2 = text_proj.proj2.weight.T
  effective noise map  M = sigma * W_Z @ W_b1 @ W_b2   (d_e x 768)
For A/B we set W_Z = I, W_b1 = sqrt(768/r) U_r, W_b2 = V_r^T, so M_r = sigma sqrt(768/r) U_r V_r^T.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .assets import XSUM_CONVENTION

ARMS = {
    "A": dict(encoder="t5-base", d_e=768, bottleneck=128, init="controlled", rank=128,
              label="Random ELF-B, controlled input projection r=128"),
    "B": dict(encoder="t5-base", d_e=768, bottleneck=768, init="controlled", rank=768,
              label="Random ELF-B, controlled input projection r=768 (full)"),
    "C": dict(encoder="t5-small", d_e=512, bottleneck=128, init="trained", rank=None,
              label="Trained ELF-B-XSum (released)"),
    "C_random": dict(encoder="t5-small", d_e=512, bottleneck=128, init="random", rank=None,
                     label="Random ELF-B with C's architecture (ELF default init)"),
}
VOCAB_SIZE = 32100   # decoder head size of the released checkpoint (unembed_bias: 32100)


def build_elf(elf_model_module, d_e: int, bottleneck: int, seed: int):
    """ELF-B with the released XSum architecture; parameters drawn by ELF's own initializers."""
    c = XSUM_CONVENTION
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = elf_model_module.ELF_B(text_encoder_dim=d_e, max_length=c["max_length"], bottleneck_dim=bottleneck,
                                   num_time_tokens=c["num_time_tokens"],
                                   num_self_cond_cfg_tokens=c["num_self_cond_cfg_tokens"],
                                   num_model_mode_tokens=c["num_model_mode_tokens"], vocab_size=VOCAB_SIZE)
    return m.float().eval().requires_grad_(False)


def random_orthogonal(n: int, seed: int) -> np.ndarray:
    """Haar-distributed orthogonal matrix (QR of a Gaussian with sign correction), float64."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


def set_controlled_projection(model, U: np.ndarray, V: np.ndarray, r: int) -> None:
    d = U.shape[0]
    assert model.text_encoder_dim == d == model.hidden_size == 768
    with torch.no_grad():
        w = model.self_cond_proj.weight            # (d, 2d): x @ w.T, first d inputs are z
        w[:, :d] = torch.eye(d, dtype=w.dtype)      # W_Z = I
        Wb1 = math.sqrt(d / r) * U[:, :r]          # (d, r)
        Wb2 = V[:, :r].T                           # (r, d)
        model.text_proj.proj1.weight.copy_(torch.from_numpy(Wb1.T.copy()).to(w.dtype))   # (r, d)
        model.text_proj.proj2.weight.copy_(torch.from_numpy(Wb2.T.copy()).to(w.dtype))   # (d, r)


def build_pair(elf_model_module, init_seed: int, uv_seed: int):
    """Paired A/B: every shared backbone tensor copied from one random initialization."""
    A = build_elf(elf_model_module, 768, ARMS["A"]["bottleneck"], init_seed)
    B = build_elf(elf_model_module, 768, ARMS["B"]["bottleneck"], init_seed + 7919)
    sa, sb = A.state_dict(), B.state_dict()
    assert sa.keys() == sb.keys()
    not_shared = sorted(k for k in sa if sa[k].shape != sb[k].shape)
    assert not_shared == ["text_proj.proj1.weight", "text_proj.proj2.weight"], not_shared
    with torch.no_grad():
        for k in sa:
            if k not in not_shared:
                sb[k].copy_(sa[k])
    U, V = random_orthogonal(768, uv_seed), random_orthogonal(768, uv_seed + 1)
    set_controlled_projection(A, U, V, ARMS["A"]["rank"])
    set_controlled_projection(B, U, V, ARMS["B"]["rank"])
    shared = [k for k in sa if k not in not_shared]
    max_diff = max(float((A.state_dict()[k] - B.state_dict()[k]).abs().max()) for k in shared)
    info = dict(init_seed=init_seed, uv_seed=uv_seed, n_shared_tensors=len(shared),
                n_shared_params=int(sum(sa[k].numel() for k in shared)), not_shared=not_shared,
                max_abs_diff_shared=max_diff)
    return A, B, info


def build_trained_c(elf_model_module, state_dict: dict):
    m = build_elf(elf_model_module, 512, 128, seed=0)
    res = m.load_state_dict(state_dict, strict=True)
    n = sum(v.numel() for v in state_dict.values())
    return m.float().eval().requires_grad_(False), dict(
        n_tensors=len(state_dict), n_params=int(n), missing=list(res.missing_keys),
        unexpected=list(res.unexpected_keys))


def noise_map(model, sigma: float) -> np.ndarray:
    """Effective linear map M (float64, d_e x 768) from one generated row's standard noise e
    to its block-0 input row (minus the constant b): row = e @ M + b."""
    d_e = model.text_encoder_dim
    Wz = model.self_cond_proj.weight.detach().double().cpu()[:, :d_e].T
    Wb1 = model.text_proj.proj1.weight.detach().double().cpu().T
    Wb2 = model.text_proj.proj2.weight.detach().double().cpu().T
    return (sigma * Wz @ Wb1 @ Wb2).numpy()


def prompt_map(model) -> tuple[np.ndarray, np.ndarray]:
    """Prompt rows enter as [C, C]: row = C @ (W_Z + W_S) @ W_b1 @ W_b2 + b. Returns (map, b)."""
    d_e = model.text_encoder_dim
    W = model.self_cond_proj.weight.detach().double().cpu()
    Wsum = (W[:, :d_e] + W[:, d_e:]).T
    Wb1 = model.text_proj.proj1.weight.detach().double().cpu().T
    Wb2 = model.text_proj.proj2.weight.detach().double().cpu().T
    b = model.self_cond_proj.bias.detach().double().cpu() @ Wb1 @ Wb2 + model.text_proj.proj2.bias.detach().double().cpu()
    return (Wsum @ Wb1 @ Wb2).numpy(), b.numpy()


def rank_diagnostics(model, sigma: float) -> dict:
    """Singular values and float64 numerical rank of the effective noise map.

    Tolerance: s_max * max(shape) * eps(float32), because the stored weights are float32."""
    M = noise_map(model, sigma)
    s = np.linalg.svd(M, compute_uv=False)
    tol = float(s[0] * max(M.shape) * np.finfo(np.float32).eps)
    rank = int((s > tol).sum())
    P, _ = prompt_map(model)
    sp = np.linalg.svd(P, compute_uv=False)
    rank_p = int((sp > sp[0] * max(P.shape) * np.finfo(np.float32).eps).sum())
    return dict(shape=list(M.shape), sigma=sigma, rank=rank, tol=tol, s_max=float(s[0]),
                s_min_nonzero=float(s[rank - 1]), s_next=float(s[rank]) if rank < len(s) else None,
                singular_values=s.tolist(),
                noise_energy_analytic=float((M ** 2).sum()),      # E||e M||^2 = ||M||_F^2
                noise_energy_target=768 * sigma ** 2,
                prompt_map_rank=rank_p, prompt_map_s_max=float(sp[0]))


def effective_basis(model, sigma: float) -> np.ndarray:
    """Orthonormal basis (d_e x k) of the noise directions that reach the backbone (row space of M).
    Coordinates e @ basis of a standard Gaussian row are i.i.d. N(0, 1)."""
    M = noise_map(model, sigma)
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    tol = s[0] * max(M.shape) * np.finfo(np.float32).eps
    return u[:, s > tol]


@dataclass
class Arm:
    name: str
    init_index: int
    model: torch.nn.Module
    encoder_name: str
    d_e: int
    meta: dict
