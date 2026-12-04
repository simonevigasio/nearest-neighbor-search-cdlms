"""Aggregation, uncertainty, plots, resource accounting and exhaustive-run estimates."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .retrieval import credit_and_rank, summarize

COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "C_random": "#f2a600", "C_alpha": "#ee7fac"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
N_BOOT = 2000


def _color(arm: str) -> str:
    return COLORS["C_alpha"] if arm.startswith("C_alpha") else COLORS.get(arm, TEXT2)


def load_unit(exp, pi: int, unit: str) -> dict | None:
    tasks = [t for t in exp.manifest()["tasks"]["test"] if t["passage"] == pi and t["unit"] == unit]
    if not tasks or not all(exp.is_done("test", t) for t in tasks):
        return None
    parts = [dict(np.load(exp.shard_dir("test", t) / "scores.npz")) for t in tasks]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "metrics"}
    out["metrics"] = list(parts[0]["metrics"])
    # every expected (candidate, seed) exactly once
    K = int(exp.passages[pi]["K"])
    pairs = out["k"].astype(np.int64) * 10 ** 9 + out["seed"].astype(np.int64)
    assert len(np.unique(pairs)) == len(pairs) == K * len(exp.test_seeds), "duplicate or missing test queries"
    return out


def credit_matrix(closer, ties, k, seed, K, seeds):
    """(K, n_seeds, L, M) top-1 credit for the global task."""
    acc, rank = credit_and_rank(closer.sum(-1), ties.sum(-1))
    si = {s: i for i, s in enumerate(seeds)}
    A = np.zeros((K, len(seeds)) + acc.shape[1:])
    R = np.zeros_like(A)
    for q in range(len(k)):
        A[k[q], si[seed[q]]] = acc[q]
        R[k[q], si[seed[q]]] = rank[q]
    return A, R


def two_way_bootstrap(diff: np.ndarray, rng, n=N_BOOT) -> np.ndarray:
    """diff: (K, S, ...) paired per-(candidate, seed) differences; resample candidates and seeds."""
    K, S = diff.shape[:2]
    out = np.empty((n,) + diff.shape[2:])
    for b in range(n):
        ki, si = rng.integers(0, K, K), rng.integers(0, S, S)
        out[b] = diff[ki][:, si].mean((0, 1))
    return out


def build(exp) -> dict:
    man = exp.manifest()
    res = dict(name=exp.name, config_hash=exp.config_hash, generated=time.strftime("%Y-%m-%d %H:%M:%S"),
               layers=exp.layers, layer_names=["block1_input"] + [f"block{l}_output" for l in range(1, 13)],
               units={}, paired={}, coverage={}, versions=man["versions"])
    credits = {}
    for pi, p in enumerate(exp.passages):
        cands = exp.candidates[pi]
        for unit in exp.units():
            d = load_unit(exp, pi, unit)
            if d is None:
                continue
            g = cands.groups(d["k"])
            s = summarize(d["closer"], d["ties"], d["k"], g, cands.counts)
            entry = dict(meta=exp.unit_meta(unit), metrics=d["metrics"], K=s["K"], chance=s["chance"],
                         within_chance=s["within_chance"], n_queries=s["n_queries"])
            for key in ("balanced_acc", "mean_rank", "median_rank", "mrr", "base_acc", "base_mean_rank",
                        "within_position_acc"):
                entry[key] = None if s[key] is None else np.asarray(s[key]).tolist()
            entry["within_position_acc_by_position"] = s["within_position_acc_by_position"].tolist()
            nested = {}
            for n in exp.nested:
                if f"nested_{n}_closer" in d:
                    sn = summarize(d[f"nested_{n}_closer"], d[f"nested_{n}_ties"], d["k"], g, cands.counts)
                    nested[n] = np.asarray(sn["balanced_acc"])[:, 0].tolist()
            full = np.asarray(s["balanced_acc"])[exp.nested_layers][:, entry["metrics"].index("euclidean")]
            nested[len(exp.ref_seeds)] = full.tolist()
            entry["nested_euclidean"] = {str(k): v for k, v in sorted(nested.items())}
            entry["nested_layers"] = [exp.layers[i] for i in exp.nested_layers]
            # true-rank histogram at the final state (Euclidean)
            _, rank = credit_and_rank(d["closer"].sum(-1), d["ties"].sum(-1))
            entry["final_rank_quantiles_euclidean"] = np.quantile(rank[:, -1, 0], [0.5, 0.9, 0.99, 1.0]).tolist()
            res["units"].setdefault(f"p{pi}", {})[unit] = entry
            credits[(pi, unit)] = credit_matrix(d["closer"], d["ties"], d["k"], d["seed"], s["K"], exp.test_seeds)
            res["coverage"].setdefault(f"p{pi}", {})[unit] = dict(
                K=s["K"], candidates_evaluated=int(len(np.unique(d["k"]))), test_queries=int(len(d["k"])),
                reference_seeds=len(exp.ref_seeds), test_seeds=len(exp.test_seeds), mode=cands.mode,
                positions=len(cands.positions), exhaustive_K=None)
    # paired differences
    rng = np.random.default_rng(12345)
    pairs_def = [("A", "B", "A_minus_B")] + [("C", "C_random", "C_minus_C_random")]
    for a_arm, b_arm, name in pairs_def:
        per_unit = []
        for pi in range(len(exp.passages)):
            for j in range(exp.n_init):
                ua = f"{a_arm}-i{j if a_arm != 'C' else 0}"
                ub = f"{b_arm}-i{j}"
                if (pi, ua) not in credits or (pi, ub) not in credits:
                    continue
                Aa, Ab = credits[(pi, ua)][0], credits[(pi, ub)][0]
                diff = Aa - Ab                                         # (K, S, L, M)
                boot = two_way_bootstrap(diff, rng)
                per_unit.append(dict(passage=pi, init=j, a=ua, b=ub, delta=diff.mean((0, 1)).tolist(),
                                     ci95=np.quantile(boot, [0.025, 0.975], axis=0).tolist(),
                                     frac_boot_le_0=(boot <= 0).mean(0).tolist(),
                                     acc_a=Aa.mean((0, 1)).tolist(), acc_b=Ab.mean((0, 1)).tolist()))
        if not per_unit:
            continue
        D = np.array([u["delta"] for u in per_unit])                     # (U, L, M)
        agg = dict(n=len(per_unit), mean=D.mean(0).tolist(), n_positive=(D > 0).sum(0).tolist(),
                   n_negative=(D < 0).sum(0).tolist())
        if len(per_unit) >= 2:
            from math import sqrt
            sd = D.std(0, ddof=1)
            tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
            tc = tcrit.get(len(per_unit), 1.96 if len(per_unit) > 30 else 2.1)
            agg.update(sd=sd.tolist(), t_ci95=[(D.mean(0) - tc * sd / sqrt(len(D))).tolist(),
                                               (D.mean(0) + tc * sd / sqrt(len(D))).tolist()])
        res["paired"][name] = dict(units=per_unit, aggregate=agg,
                                   note="per-unit CI: two-way (candidate x test-seed) paired bootstrap, "
                                        "conditional on that passage and initialization; aggregate: across "
                                        "(passage, initialization) units")
    # checks, whitening, rival, resources
    for f in ("checks.json",):
        if (exp.run_dir / f).exists():
            res["checks"] = json.loads((exp.run_dir / f).read_text())
    res["whitening"] = {}
    for pi in range(len(exp.passages)):
        for unit in exp.units():
            w = exp.shard_dir("merged", dict(passage=pi, unit=unit)) / "whitening.json"
            if w.exists():
                res["whitening"].setdefault(f"p{pi}", {})[unit] = json.loads(w.read_text())["info"]
    res["rival"] = []
    for t in man["tasks"]["rival"]:
        f = exp.shard_dir("rival", t) / "rival.json"
        if f.exists():
            r = json.loads(f.read_text())
            res["rival"].append(dict(passage=t["passage"], unit=t["unit"], **r))
    res["resources"] = resources(exp)
    res["exhaustive_estimate"] = exhaustive_estimate(exp, res["resources"])
    return res


def resources(exp) -> dict:
    man = exp.manifest()
    out = {}
    for stage, tasks in man["tasks"].items():
        disk = "merged" if stage == "merge" else stage
        metas = [json.loads((exp.shard_dir(disk, t) / "meta.json").read_text()) for t in tasks if exp.is_done(disk, t)]
        if not metas:
            continue
        sec = sum(m["seconds"] for m in metas)
        ex = sum(m.get("n_examples", 0) for m in metas)
        d = dict(tasks_done=len(metas), tasks_total=len(tasks), seconds=sec, examples=ex,
                 device=sorted({m["device"] for m in metas}),
                 host_maxrss_gib=max(m["resources"]["host_maxrss_gib"] for m in metas),
                 slurm_job_ids=sorted({m["slurm"].get("SLURM_ARRAY_JOB_ID", m["slurm"].get("SLURM_JOB_ID"))
                                       for m in metas if m["slurm"]}))
        gpu = [m["resources"].get("gpu_peak_allocated_gib") for m in metas if "gpu_peak_allocated_gib" in m["resources"]]
        if gpu:
            d["gpu_peak_allocated_gib"] = max(gpu)
            d["gpu_hours"] = sec / 3600
        if ex:
            d["examples_per_second"] = ex / sec
        if stage == "test":
            d["forward_seconds"] = sum(m.get("forward_seconds", 0) for m in metas)
            d["retrieval_seconds"] = sum(m.get("retrieval_seconds", 0) for m in metas)
            d["query_candidate_pairs"] = sum(m.get("n_examples", 0) * m.get("K", 0) for m in metas)
        if stage == "rival":
            r = [json.loads((exp.shard_dir("rival", t) / "rival.json").read_text())
                 for t in tasks if exp.is_done("rival", t)]
            d["restarts_completed"] = sum(x["n_starts"] for x in r)
            d["optimizer_steps_completed"] = sum(x["n_starts"] * x["steps"] for x in r)
            d["seconds_per_step_by_layer"] = {str(x["layer"]): x["seconds_per_step"] for x in r}
        out[stage] = d
    du = sum(f.stat().st_size for f in exp.run_dir.rglob("*") if f.is_file())
    out["run_dir_bytes"] = du
    return out


def exhaustive_estimate(exp, resv: dict) -> dict:
    """Resource estimate (not a measurement) for exhaustive single-token neighbourhoods."""
    fw = [resv.get(s) for s in ("ref", "test") if resv.get(s)]
    if not fw:
        return {}
    eps = sum(x["examples"] for x in fw) / sum(x["seconds"] for x in fw)
    t = resv.get("test", {})
    qc = t.get("query_candidate_pairs") or 0
    ret_per_qc = t["retrieval_seconds"] / qc if qc else None
    V = len(__import__("elfrank.prompts", fromlist=["x"]).allowed_ids(exp.tokenizer))
    out = dict(measured_examples_per_second=eps, device=fw[0]["device"], allowed_vocabulary=V,
               retrieval_seconds_per_query_candidate_all_layers_3_metrics=ret_per_qc, passages=[])
    n_seeds = len(exp.ref_seeds) + len(exp.test_seeds)
    for pi, p in enumerate(exp.passages):
        L = int(p["n_editable"])
        K = 1 + L * (V - 1)
        fwd = K * n_seeds
        Kpos = V                                                  # one position, all tokens, plus p
        e = dict(passage=pi, editable_positions=L, K_exhaustive=K, forwards_per_model=fwd,
                 forward_hours_per_model=fwd / eps / 3600,
                 centroid_bytes_per_layer=K * 64 * 768 * 4,
                 retrieval_hours_per_model_all_layers=(K * len(exp.test_seeds) * K * ret_per_qc / 3600) if ret_per_qc else None,
                 single_position_K=Kpos, single_position_forward_hours_per_model=Kpos * n_seeds / eps / 3600,
                 single_position_centroid_bytes_per_layer=Kpos * 64 * 768 * 4)
        out["passages"].append(e)
    rv = resv.get("rival")
    if rv:
        out["rival_seconds_per_step_by_layer"] = rv["seconds_per_step_by_layer"]
    return out


# ----------------------------------------------------------------------------- plots

def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)


def plots(exp, res: dict, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    x = np.array(res["layers"])
    xt = ["in"] + [str(i) for i in range(1, 13)]
    for pkey, units in res["units"].items():
        metrics = next(iter(units.values()))["metrics"]
        # layerwise accuracy, one panel per metric
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), sharey=True)
        for ax, m in zip(np.atleast_1d(axes), metrics):
            mi = metrics.index(m)
            for unit, e in units.items():
                arm = exp.unit_arm(unit)
                y = np.array(e["balanced_acc"])[:, mi]
                ax.plot(x, y, color=_color(arm), lw=2, marker="o", ms=4, label=f"{unit}")
            ax.axhline(next(iter(units.values()))["chance"], color=TEXT2, lw=1, ls="--")
            ax.set_title(f"{m}", fontsize=10, color=TEXT)
            ax.set_xticks(x, xt)
            ax.set_xlabel("state (block input / block output)")
            _style(ax)
        np.atleast_1d(axes)[0].set_ylabel("balanced top-1 accuracy")
        np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{exp.name} {pkey}: nearest-centroid recovery among K={next(iter(units.values()))['K']} "
                     "candidates (dashed: chance)", fontsize=10, color=TEXT)
        fig.tight_layout()
        f = out / f"accuracy_layers_{pkey}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f.name)
        # within-position accuracy and mean rank
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        mi = metrics.index("euclidean")
        for unit, e in units.items():
            c = _color(exp.unit_arm(unit))
            axes[0].plot(x, np.array(e["within_position_acc"])[:, mi], color=c, lw=2, marker="o", ms=4, label=unit)
            axes[1].plot(x, np.array(e["mean_rank"])[:, mi], color=c, lw=2, marker="o", ms=4, label=unit)
        axes[0].axhline(next(iter(units.values()))["within_chance"], color=TEXT2, lw=1, ls="--")
        axes[0].set_title("within-position retrieval (Euclidean)", fontsize=10, color=TEXT)
        axes[1].set_title("mean rank of the true centroid (Euclidean)", fontsize=10, color=TEXT)
        axes[1].set_yscale("log")
        for ax in axes:
            ax.set_xticks(x, xt)
            _style(ax)
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        f = out / f"within_position_and_rank_{pkey}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f.name)
        # N_ref sensitivity at selected layers
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for unit, e in units.items():
            ns = sorted(int(n) for n in e["nested_euclidean"])
            li = len(e["nested_layers"]) - 1
            y = [e["nested_euclidean"][str(n)][li] for n in ns]
            ax.plot(ns, y, color=_color(exp.unit_arm(unit)), lw=2, marker="o", ms=5, label=unit)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N_ref (nested reference subsets, same test bank)")
        ax.set_ylabel(f"balanced accuracy, state {e['nested_layers'][-1]}")
        ax.set_title("Sensitivity to the number of reference draws (Euclidean)", fontsize=10, color=TEXT)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        fig.tight_layout()
        f = out / f"nref_sensitivity_{pkey}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f.name)
    # paired difference A - B
    if "A_minus_B" in res["paired"]:
        pr = res["paired"]["A_minus_B"]
        metrics = next(iter(next(iter(res["units"].values())).values()))["metrics"]
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), sharey=True)
        for ax, m in zip(np.atleast_1d(axes), metrics):
            mi = metrics.index(m)
            for u in pr["units"]:
                d = np.array(u["delta"])[:, mi]
                lo, hi = np.array(u["ci95"])[0][:, mi], np.array(u["ci95"])[1][:, mi]
                ax.fill_between(x, lo, hi, color=COLORS["A"], alpha=0.15, lw=0)
                ax.plot(x, d, color=COLORS["A"], lw=2 if len(pr["units"]) == 1 else 1, marker="o", ms=4,
                        alpha=1 if len(pr["units"]) == 1 else 0.5)
            if pr["aggregate"]["n"] > 1:
                ax.plot(x, np.array(pr["aggregate"]["mean"])[:, mi], color=TEXT, lw=2, label="mean over units")
            ax.axhline(0, color=TEXT2, lw=1)
            ax.set_title(m, fontsize=10, color=TEXT)
            ax.set_xticks(x, xt)
            _style(ax)
        np.atleast_1d(axes)[0].set_ylabel("Acc(A, r=128) - Acc(B, r=768)")
        fig.suptitle("Paired layerwise difference; band: 95% two-way bootstrap (candidates x test seeds)",
                     fontsize=10, color=TEXT)
        fig.tight_layout()
        f = out / "paired_difference_A_minus_B.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f.name)
    # rival residuals
    if res["rival"]:
        rv = res["rival"]
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for r in rv:
            arm = exp.unit_arm(r["unit"])
            steps = [c["step"] for c in r["curve"]]
            best = np.minimum.accumulate(np.array([c["residual"] for c in r["curve"]]), axis=0).min(1)
            ls = "-" if r["layer"] == max(x["layer"] for x in rv) else ":"
            ax.plot(steps, best, color=_color(arm), lw=2, ls=ls,
                    label=f"{r['unit']} L{r['layer']} k={r['pair']['rival']}")
        ax.set_yscale("log")
        ax.set_xlabel("Adam step")
        ax.set_ylabel("best residual  ||h(q,v)-h(p,e)|| / sqrt(768 G)")
        ax.set_title("Rival-noise optimization (best over starts)", fontsize=10, color=TEXT)
        ax.legend(fontsize=6, frameon=False, ncol=2)
        _style(ax)
        fig.tight_layout()
        f = out / "rival_residuals.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f.name)
    return files


def write(exp) -> dict:
    out = exp.run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    res = build(exp)
    res["plots"] = plots(exp, res, out)
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    tmp.replace(out / "results.json")
    # flat CSV
    rows = ["passage,unit,layer,metric,balanced_acc,chance,mean_rank,base_acc,within_position_acc,within_chance"]
    for pkey, units in res["units"].items():
        for unit, e in units.items():
            for li, l in enumerate(res["layers"]):
                for mi, m in enumerate(e["metrics"]):
                    rows.append(",".join(str(v) for v in (
                        pkey, unit, l, m, e["balanced_acc"][li][mi], e["chance"], e["mean_rank"][li][mi],
                        e["base_acc"][li][mi] if e["base_acc"] else "", e["within_position_acc"][li][mi],
                        e["within_chance"])))
    (out / "layerwise.csv").write_text("\n".join(rows) + "\n")
    return res
