"""One observation: the first conditional denoising call of ELF at t = 0.

Upstream sampling (generation.test_generation_cond -> generation_utils._generate_samples_single_batch
-> sampling_utils._forward_sample_self_cond) does, for the first call:
  z       = restore_cond(sigma * e, C, cond_mask)          # e ~ N(0, I) on all 1088 rows
  x_prev  = restore_cond(0, C, cond_mask)                  # zero self-conditioning, clean prompt
  out     = model([z, x_prev], t=0, self_cond_cfg_scale=1) # no attention mask, decoder mode off
C are the T5 prompt latents (latent - 0) / 0.2; prompt rows attend only to the prompt in T5.
The CFG=2 unconditional call is a separate call and is not observed.

Inside ELF the sequence is [4 time + 4 SC-CFG prefix | 4 mode tokens (x0) | 1088 language rows].
We record the input of block 1 and the residual-stream output of every block (13 states), keeping
only the G = max_length - max_input_length = 64 real generated rows P .. P+G-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .assets import XSUM_CONVENTION


@dataclass(frozen=True)
class Layout:
    P: int                  # prompt length (rows 0..P-1)
    max_length: int = XSUM_CONVENTION["max_length"]
    G: int = XSUM_CONVENTION["max_length"] - XSUM_CONVENTION["max_input_length"]
    offset: int = (XSUM_CONVENTION["num_time_tokens"] + XSUM_CONVENTION["num_self_cond_cfg_tokens"]
                   + XSUM_CONVENTION["num_model_mode_tokens"])

    @property
    def gen_positions(self) -> np.ndarray:          # language-row indices of the generated rows
        return np.arange(self.P, self.P + self.G)

    @property
    def gen_block_rows(self) -> np.ndarray:         # row indices inside the transformer blocks
        return self.offset + self.gen_positions

    @property
    def noise_positions(self) -> np.ndarray:        # every non-prompt row carries noise
        return np.arange(self.P, self.max_length)

    def to_json(self) -> dict:
        return dict(P=self.P, max_length=self.max_length, G=self.G, block_row_offset=self.offset,
                    prompt_rows=[0, self.P - 1], generated_rows=[int(self.P), int(self.P + self.G - 1)],
                    padding_noise_rows=[int(self.P + self.G), self.max_length - 1],
                    generated_block_rows=[int(self.gen_block_rows[0]), int(self.gen_block_rows[-1])],
                    excluded=["4 time + 4 SC-CFG prefix rows", "4 mode rows", "prompt rows", "padding noise rows"])


@torch.no_grad()
def encode_prompts(encoder, ids: np.ndarray, device, latent_mean=XSUM_CONVENTION["latent_mean"],
                   latent_std=XSUM_CONVENTION["latent_std"], batch: int = 16) -> torch.Tensor:
    """T5 latents of the prompt alone (equal to the official 2-D masked encoding of the prompt rows,
    checked in checks.py), normalized as encoder_utils.encode_text, in float32."""
    outs = []
    for i in range(0, len(ids), batch):
        x = torch.from_numpy(ids[i:i + batch]).to(device)
        h = encoder(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
        outs.append(((h.float() - latent_mean) / latent_std))
    return torch.cat(outs, 0)


def make_noise(seed: int, d_e: int, max_length: int = XSUM_CONVENTION["max_length"]) -> torch.Tensor:
    """Standard Gaussian noise for all language rows, generated on CPU (device-independent)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((max_length, d_e), generator=g, dtype=torch.float32)


def build_input(cond: torch.Tensor, noise: torch.Tensor, sigma: float) -> torch.Tensor:
    """[z, x_prev] for the first call. cond: (B, P, d_e); noise: (1088, d_e) or (B, 1088, d_e)."""
    B, P, d = cond.shape
    if noise.dim() == 2:
        noise = noise.unsqueeze(0).expand(B, -1, -1)
    z = sigma * noise
    z = torch.cat([cond, z[:, P:]], dim=1)                          # restore_cond(sigma e, C, mask)
    x_prev = torch.cat([cond, torch.zeros_like(z[:, P:])], dim=1)   # restore_cond(0, C, mask)
    return torch.cat([z, x_prev], dim=-1)


class _Stop(Exception):
    pass


class Observer:
    """Forward hooks on the official module; returns the generated rows of all 13 states."""

    def __init__(self, model, layout: Layout, layers=None, keep_full_block0: bool = False):
        self.model, self.layout = model, layout
        self.n_states = len(model.blocks) + 1
        self.layers = list(range(self.n_states)) if layers is None else sorted(layers)
        self.stop_after = max(self.layers)             # truncate the forward when possible
        self.keep_full_block0 = keep_full_block0
        self.rows = torch.as_tensor(layout.gen_block_rows)
        self.alpha_hook = None                          # optional block-0 input intervention

    def _grab(self, x):
        return x[:, self.rows.to(x.device)]

    def run(self, x: torch.Tensor, grad: bool = False) -> dict:
        model = self.model
        B = x.shape[0]
        states, full0 = {}, {}
        hooks = []

        def pre0(_mod, args, kwargs=None):
            h = args[0]
            if self.alpha_hook is not None:
                h = self.alpha_hook(h)
            if self.keep_full_block0:
                full0["x"] = h
            if 0 in self.layers:
                states[0] = self._grab(h)
            if self.stop_after == 0:
                raise _Stop
            if self.alpha_hook is not None:
                return (h,) + tuple(args[1:])
            return None

        hooks.append(model.blocks[0].register_forward_pre_hook(pre0))
        for i, blk in enumerate(model.blocks):
            def post(_mod, _args, out, i=i):
                if i + 1 in self.layers:
                    states[i + 1] = self._grab(out)
                if i + 1 == self.stop_after and self.stop_after < self.n_states - 1:
                    raise _Stop
            hooks.append(blk.register_forward_hook(post))
        t = torch.zeros(B, device=x.device, dtype=x.dtype)
        sc = torch.ones(B, device=x.device, dtype=x.dtype)
        out = None
        try:
            with torch.set_grad_enabled(grad):
                out = model(x, t, deterministic=True, self_cond_cfg_scale=sc)[0]
        except _Stop:
            pass
        finally:
            for h in hooks:
                h.remove()
        res = dict(states=torch.stack([states[l] for l in self.layers], dim=1), output=out)  # (B, L, G, d)
        if self.keep_full_block0:
            res["block0_input"] = full0["x"]
        return res
