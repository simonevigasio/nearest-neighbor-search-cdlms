"""Can a rival prompt q reproduce the observation h_l(p, e) by changing its own noise v?

  minimize_v  r(v) = || h_l(q, v) - h_l(p, e) ||_2 / sqrt(768 G)

over the noise of every non-prompt row (the generated rows and the padding noise rows that share the
attention context). Several starts (the reference noise e itself and independent Gaussian draws)
are optimized one at a time with L-BFGS (strong-Wolfe line search, objective r^2) under the same
iteration/evaluation budget for every arm. The best residual is an
upper bound on the attainable mismatch; it is not a certificate that none smaller exists.
Forwards run in float32 (the official module casts its inputs to float32, so a float64 forward is
not possible without editing it); the float32 noise floor is measured and reported.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .observe import Layout, Observer, build_input, make_noise


def _chi2_z(sq: float, dim: int) -> float:
    return (sq - dim) / math.sqrt(2 * dim)


def noise_stats(v: torch.Tensor, layout: Layout, basis: np.ndarray) -> dict:
    """v: (R, d_e) standardized noise of the non-prompt rows (z = sigma v)."""
    v = v.detach().double().cpu()
    R, d_e = v.shape
    gen = v[: layout.G]
    eff = v @ torch.from_numpy(basis)                      # coordinates that reach the backbone
    eff_gen = eff[: layout.G]
    out = {}
    for name, x in (("all_noise_rows", v), ("generated_rows", gen), ("effective_all", eff),
                    ("effective_generated", eff_gen)):
        sq, dim = float((x ** 2).sum()), x.numel()
        out[name] = dict(dim=dim, mean_square=sq / dim, chi2_z=_chi2_z(sq, dim), max_abs=float(x.abs().max()))
    return out


def optimize(model, layout: Layout, cond_p: torch.Tensor, cond_q: torch.Tensor, e_ref: torch.Tensor,
             layer: int, sigma: float, start_seeds: list[int], steps: int, lr: float, log_every: int,
             basis: np.ndarray, device) -> dict:
    """cond_p, cond_q: (1, P, d_e); e_ref: (1088, d_e) standard noise of the reference observation."""
    obs = Observer(model, layout, layers=[layer])
    norm = math.sqrt(model.hidden_size * layout.G)
    R = layout.max_length - layout.P
    with torch.no_grad():
        target = obs.run(build_input(cond_p, e_ref.to(device), sigma))["states"][:, 0]      # (1, G, d)
        # float32 noise floor: the same input inside a batch of 3 with different companions
        comp = torch.stack([e_ref, make_noise(start_seeds[0], e_ref.shape[1]), make_noise(start_seeds[-1], e_ref.shape[1])])
        t3 = obs.run(build_input(cond_p.expand(3, -1, -1), comp.to(device), sigma))["states"][:, 0]
        floor = float((t3[0] - target[0]).norm() / norm)
        # same prompt, fresh noise: the typical within-prompt spread of the observation
        fresh = float(((t3[1:] - target).flatten(1).norm(dim=1) / norm).mean())
    starts = [e_ref[layout.P:]] + [make_noise(s, e_ref.shape[1])[layout.P:] for s in start_seeds]
    start_names = ["reference_noise"] + [f"gaussian_seed_{s}" for s in start_seeds]
    S = len(starts)
    pad = torch.zeros((1, layout.P, e_ref.shape[1]), device=device)
    curves, best, best_v, n_evals = [], [], [], []
    t0 = time.time()
    for v0 in starts:
        # L-BFGS with strong-Wolfe line search on r(v)^2, one start at a time, identical budget per arm
        v = v0.to(device).clone().unsqueeze(0).requires_grad_(True)
        opt = torch.optim.LBFGS([v], lr=1.0, max_iter=steps, max_eval=int(1.25 * steps), history_size=20,
                                tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")
        trace, state = [], dict(best=float("inf"), v=v0.clone())

        def closure():
            opt.zero_grad(set_to_none=True)
            h = obs.run(build_input(cond_q, torch.cat([pad, v], 1), sigma), grad=True)["states"][:, 0]
            r = (h - target).norm() / norm
            (r ** 2).backward()
            rv = float(r.detach())
            trace.append(rv)
            if rv < state["best"]:
                state["best"], state["v"] = rv, v.detach()[0].cpu().clone()
            return r.detach() ** 2

        if steps > 0:
            opt.step(closure)
        else:
            closure()
        curves.append(trace)
        best.append(state["best"])
        best_v.append(state["v"])
        n_evals.append(len(trace))
    n = max(n_evals)
    curve = [dict(step=i, residual=[min(c[: i + 1]) if i < len(c) else min(c) for c in curves])
             for i in range(0, n, max(1, log_every))] + [dict(step=n - 1, residual=best)]
    best = torch.tensor(best)
    elapsed = time.time() - t0
    gauss = [noise_stats(make_noise(s + 7, e_ref.shape[1])[layout.P:], layout, basis) for s in start_seeds]
    return dict(layer=layer, steps=steps, optimizer="L-BFGS (strong Wolfe), objective r^2", precision="float32",
                n_starts=S, start_names=start_names, normalizer=norm, n_noise_rows=R,
                function_evaluations=n_evals, raw_traces=curves,
                start_residual=[c[0] for c in curves], best_residual=best.tolist(),
                best_overall=float(best.min()), best_start=start_names[int(best.argmin())], curve=curve,
                float32_noise_floor=floor, same_prompt_fresh_noise_distance=fresh,
                fitted_noise=[noise_stats(best_v[i], layout, basis) for i in range(S)],
                gaussian_reference=gauss, seconds=elapsed, seconds_per_step=elapsed / max(1, sum(n_evals)))
