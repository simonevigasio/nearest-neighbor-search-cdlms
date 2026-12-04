"""Structural checks, run before every experiment (and as the AAU smoke test).

Each check returns (passed, details). With strict=True any failure raises SystemExit(1).
"""

from __future__ import annotations

import contextlib
import copy
import math
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from . import assets, models
from .assets import XSUM_CONVENTION
from .observe import Layout, Observer, build_input, encode_prompts, make_noise
from .rival import optimize


def gpu_check(require_gpu: bool) -> dict:
    d = dict(cuda_available=torch.cuda.is_available(), torch=torch.__version__, cuda=torch.version.cuda,
             cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None)
    if shutil.which("nvidia-smi"):
        try:
            d["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True, timeout=30)
            d["nvidia_smi_query"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True, timeout=30).strip()
        except Exception as exc:                           # noqa: BLE001
            d["nvidia_smi_error"] = repr(exc)
    if torch.cuda.is_available():
        x = torch.randn(256, 256, device="cuda")
        d["gpu_name"] = torch.cuda.get_device_name(0)
        d["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        d["executes_on_gpu"] = bool((x @ x).is_cuda)
    d["passed"] = (not require_gpu) or bool(d.get("executes_on_gpu"))
    return d


class _OfficialEncoder(torch.nn.Module):
    """Adapter so upstream encoder_utils.encode_text can call a HF T5EncoderModel."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, input_ids, attention_mask=None, deterministic=True):
        return self.hf(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class _KeepFloat64(TorchFunctionMode):
    """Inside this context, float64 tensors are never cast down to float32.

    HF T5 casts to float32 on purpose for half-precision safety: the attention softmax runs on
    `scores.float()` and T5LayerNorm computes its variance via `.to(torch.float32)`, whatever the
    model dtype. A `.double()` T5 therefore still rounds in float32 there. On CPU that rounding came
    out identical for the 1088-row masked and the prompt-only encodings (max |diff| 1.8e-13), but GPU
    float32 kernels round differently by row length (V100: 1e-6 / 5e-5 for t5-small / t5-base), which
    would mask what the float64 comparison is meant to isolate. `n` counts the casts skipped.
    """

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        x = args[0] if args else None
        if isinstance(x, torch.Tensor) and x.dtype == torch.float64:
            if func is torch.Tensor.float and not kwargs:
                self.n += 1
                return x
            if func is torch.Tensor.to:
                target = kwargs.get("dtype", next((a for a in args[1:] if isinstance(a, torch.dtype)), None))
                rest = [a for a in args[1:] if not isinstance(a, torch.dtype)]
                if target == torch.float32 and not rest and set(kwargs) <= {"dtype"}:
                    self.n += 1
                    return x
        return func(*args, **kwargs)


def run_checks(exp, strict: bool) -> dict:
    """exp: pipeline.Experiment with assets/models loaded lazily."""
    out, failures = {}, []

    def record(name, passed, **details):
        out[name] = dict(passed=bool(passed), **details)
        if not passed:
            failures.append(name)

    g = gpu_check(exp.require_gpu)
    record("gpu", g.pop("passed"), **g)
    dev = exp.device
    sigma = exp.sigma
    psg = exp.passages[0]
    cands = exp.candidates[0]
    layout = exp.layout(0)

    # tokenizer / encoder id compatibility
    sp = {n: assets.sha256(exp.paths[n.replace("-", "_")] / "spiece.model") for n in ("t5-small", "t5-base")}
    tj = {n: assets.sha256(exp.paths[n.replace("-", "_")] / "tokenizer.json") for n in ("t5-small", "t5-base")}
    emb = {n: exp.encoder(n).get_input_embeddings().weight.shape[0] for n in ("t5-small", "t5-base")}
    ids = cands.ids(np.arange(min(len(cands), 2)))
    record("tokenizer_compatibility", sp["t5-small"] == sp["t5-base"] and tj["t5-small"] == tj["t5-base"]
           and emb["t5-small"] == emb["t5-base"] == 32128 and int(ids.max()) < 32100,
           spiece_sha256=sp, tokenizer_json_sha256=tj, embedding_rows=emb, max_candidate_id=int(ids.max()))

    # checkpoint coverage
    c_meta = exp.unit_meta("C-i0")
    record("checkpoint_coverage", not c_meta["load"]["missing"] and not c_meta["load"]["unexpected"],
           **c_meta["load"], step=c_meta.get("checkpoint_step"), weights_key=c_meta.get("weights_key"))

    # pairing of A and B
    if "A" in exp.arms and "B" in exp.arms:
        pinfo = exp.pair_info(0)
        record("ab_pairing", pinfo["max_abs_diff_shared"] == 0.0, **pinfo)

    # input-map ranks (float64)
    ranks = {}
    for unit in exp.units_for_checks():
        m = exp.model(unit)
        rd = models.rank_diagnostics(m, sigma)
        rd = {k: v for k, v in rd.items() if k != "singular_values"} | dict(
            singular_values_head=rd["singular_values"][:5], singular_values_tail=rd["singular_values"][-5:])
        ranks[unit] = rd
    ok = True
    if "A-i0" in ranks:
        ok &= ranks["A-i0"]["rank"] == 128
        ok &= abs(ranks["A-i0"]["noise_energy_analytic"] / (768 * sigma ** 2) - 1) < 1e-4
    if "B-i0" in ranks:
        ok &= ranks["B-i0"]["rank"] == 768
        ok &= abs(ranks["B-i0"]["noise_energy_analytic"] / (768 * sigma ** 2) - 1) < 1e-4
    record("input_rank", ok, tolerance_rule="s_max * max(shape) * eps(float32), computed in float64", ranks=ranks)

    # official T5 masked encoding == prompt-only encoding
    eu = exp.elf["encoder_utils"]
    tok_target = np.asarray(exp.table.column("input_ids")[psg["row"]].as_py(), dtype=np.int64)
    base = cands.base
    L = XSUM_CONVENTION["max_length"]
    seq = np.concatenate([base, tok_target])[:L]
    total = len(seq)
    seq = np.concatenate([seq, np.full(L - total, exp.tokenizer.eos_token_id)])
    pos = np.arange(L)[None]
    is_cond, is_valid = pos < len(base), pos < total
    enc_attn, _, cond_mask = eu.build_self_attn_cond_masks(is_cond, is_valid, xp=np)
    enc_diffs, enc_diffs64, norms64 = {}, {}, {}
    for name in ("t5-small", "t5-base"):
        hf = exp.encoder(name)
        for dt, store in ((torch.float32, enc_diffs), (torch.float64, enc_diffs64)):
            enc = hf if dt == torch.float32 else copy.deepcopy(hf).double()
            keep = _KeepFloat64()
            with torch.no_grad(), (keep if dt == torch.float64 else contextlib.nullcontext()):
                off = eu.encode_text(torch.from_numpy(seq[None]).to(dev), torch.from_numpy(enc_attn).to(dev, dt),
                                     _OfficialEncoder(enc), 0.0, 0.2, use_bf16=False)[:, : len(base)]
                x = torch.from_numpy(base[None]).to(dev)
                mine = (enc(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state - 0.0) / 0.2
            store[name] = float((off - mine).abs().max())
            store[name + "_max_abs_value"] = float(mine.abs().max())
            if dt == torch.float64:
                norms64[name] = dict(float32_casts_skipped=keep.n, output_dtypes=[str(off.dtype), str(mine.dtype)])
            del enc
    record("t5_prompt_encoding_matches_official", max(enc_diffs64[n] for n in ("t5-small", "t5-base")) <= 1e-9
           and all(norms64[n]["float32_casts_skipped"] > 0 for n in ("t5-small", "t5-base")),
           max_abs_diff_float64=enc_diffs64, max_abs_diff_float32=enc_diffs, tolerance_float64=1e-9,
           float64_run=norms64,
           note="decided in float64 (a semantic mismatch cannot hide there), with HF T5's internal float32 "
                "casts (attention softmax, layer-norm variance) skipped in the float64 run only; the float32 "
                "difference is "
                "shape-dependent rounding between the 1088-row masked and the prompt-only encoding")

    # input construction == official restore_cond; official sampler output == hooked model output (C)
    samp = exp.elf["sampling"]
    k2 = np.arange(min(len(cands), 2))
    input_diffs, sampler_diff, l0, l1, hooks_ok, energy = {}, None, {}, {}, {}, {}
    for unit in exp.units_for_checks():
        m, d_e = exp.model(unit), exp.unit_d_e(unit)
        cond = exp.cond(0, exp.unit_encoder(unit), k2)
        e = make_noise(exp.ref_seeds[0], d_e).to(dev)
        B = cond.shape[0]
        cond_full = torch.zeros((B, L, d_e), device=dev)
        cond_full[:, : layout.P] = cond
        mask = torch.zeros((B, L), device=dev)
        mask[:, : layout.P] = 1
        z = samp.restore_cond(sigma * e.expand(B, -1, -1), cond_full, mask)
        xprev = samp.restore_cond(torch.zeros_like(z), cond_full, mask)
        x_off = torch.cat([z, xprev], -1)
        x_mine = build_input(cond, e, sigma)
        input_diffs[unit] = float((x_off - x_mine).abs().max())
        obs = Observer(m, layout, keep_full_block0=True)
        last = {}
        hk = m.blocks[-1].register_forward_hook(lambda _m, _a, o: last.__setitem__("h", o))
        with torch.no_grad():
            res = obs.run(x_mine)
        hk.remove()
        st = res["states"]
        hooks_ok[unit] = dict(shape=list(st.shape), n_states=st.shape[1],
                              final_layer_from_hook_max_diff=float(
                                  (m.final_layer(last["h"][:, layout.offset:]) - res["output"]).abs().max()),
                              last_state_equals_block12=float((last["h"][:, layout.gen_block_rows] - st[:, -1]).abs().max()))
        if unit.startswith("C-"):
            cfg = SimpleNamespace(t_eps=XSUM_CONVENTION["t_eps"], self_cond_prob=XSUM_CONVENTION["self_cond_prob"],
                                  num_self_cond_cfg_tokens=XSUM_CONVENTION["num_self_cond_cfg_tokens"],
                                  denoiser_noise_scale=sigma)
            with torch.no_grad():
                _, x_pred = samp._forward_sample_self_cond(m, z, torch.zeros(B, device=dev), None, cfg, 1.0,
                                                           cond_full, mask)
            gp = torch.as_tensor(layout.gen_positions)
            sampler_diff = float((x_pred[:, gp] - res["output"][:, gp]).abs().max())
        # layer-0 same-noise control and first prompt-dependent layer
        l0[unit] = float((st[1, 0] - st[0, 0]).abs().max())
        l1[unit] = float((st[1, 1] - st[0, 1]).abs().max())
        # energies at block-0 input: generated rows and prompt rows, minus the constant b
        _, bvec = models.prompt_map(m)
        b = torch.from_numpy(bvec).float().to(dev)
        x0 = res["block0_input"][0]
        gen_rows = x0[layout.gen_block_rows] - b
        pr_rows = x0[layout.offset: layout.offset + layout.P]
        energy[unit] = dict(generated_row_energy_empirical=float((gen_rows ** 2).sum(-1).mean()),
                            ab_design_target_768_sigma2=768 * sigma ** 2,
                            generated_row_energy_analytic=float((models.noise_map(m, sigma) ** 2).sum()),
                            prompt_row_energy=float((pr_rows ** 2).sum(-1).mean()),
                            prompt_row_energy_minus_b=float(((pr_rows - b) ** 2).sum(-1).mean()),
                            noise_input_energy=float(((sigma * e[layout.gen_positions]) ** 2).sum(-1).mean()),
                            prompt_input_energy=float((cond[0] ** 2).sum(-1).mean()))
    record("input_matches_official_restore_cond", max(input_diffs.values()) == 0.0, max_abs_diff=input_diffs)
    if sampler_diff is not None:
        record("official_sampler_matches_hooked_forward_C", sampler_diff <= 1e-5, max_abs_diff=sampler_diff,
               tolerance=1e-5)
    record("hooks", all(h["n_states"] == 13 and h["final_layer_from_hook_max_diff"] == 0.0
                        and h["last_state_equals_block12"] == 0.0 for h in hooks_ok.values()), units=hooks_ok)
    record("layer0_same_noise_identical_across_prompts", max(l0.values()) == 0.0, max_abs_diff_layer0=l0,
           max_abs_diff_layer1=l1, note="layer 1 must differ: first prompt-dependent interaction")
    record("energies", True, units=energy)

    # one gradient step on a rival noise vector
    unit = exp.units_for_checks()[0]
    m = exp.model(unit)
    cond = exp.cond(0, exp.unit_encoder(unit), np.arange(2))
    r = optimize(m, layout, cond[:1], cond[1:2], make_noise(exp.test_seeds[0], exp.unit_d_e(unit)), 1, sigma,
                 [exp.rival_seed_base], steps=1, lr=0.05, log_every=1,
                 basis=models.effective_basis(m, sigma), device=dev)
    rr = r["curve"]
    ok = all(math.isfinite(x) for tr in r["raw_traces"] for x in tr) and \
        all(len(tr) >= 2 for tr in r["raw_traces"]) and min(r["best_residual"]) <= min(r["start_residual"])
    record("rival_gradient_step", ok and r["raw_traces"][1][-1] < r["raw_traces"][1][0], unit=unit,
           traces=r["raw_traces"], function_evaluations=r["function_evaluations"],
           note="one L-BFGS iteration per start; the Gaussian start must decrease")

    out["failures"] = failures
    out["passed"] = not failures
    if strict and failures:
        print("CHECKS FAILED:", failures)
        raise SystemExit(1)
    return out
