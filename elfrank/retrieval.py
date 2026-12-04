"""Nearest-centroid prompt retrieval, exact and streaming.

Reference statistics (from the reference seed bank only):
  centroid  mu_{l,q} = mean_i h_l(q, e_i^ref)                     (flattened G x 768)
  nested    the same with the first N in nested_n_ref reference seeds (same test bank later)
  channel covariance of within-prompt residuals, per layer:
     S_l = [sum_{q,i,g} h h^T - N sum_{q,g} mu_{q,g} mu_{q,g}^T] / (K G (N-1))
  (the flattened 49152^2 covariance is too large, so the 768 x 768 channel covariance is
   estimated after subtracting the prompt-and-position mean and applied to every row).
Whitening: Sigma = (1-rho) S + rho tr(S)/d I with rho from the closed-form Oracle Approximating
Shrinkage estimator (Chen et al., 2010) on the reference residuals, floored at min_shrinkage
(prespecified); no test data are used. W = Sigma^{-1/2}.

Scoring: for each test observation and each candidate, squared Euclidean, cosine and whitened
squared Euclidean distances in float64. A candidate is "closer" if d < d_true - tol and "tied" if
|d - d_true| <= tol. tol = tie_rtol * (||h||^2 + ||mu_true||^2) for the squared distances (the
float64 rounding scale of the expanded form) and tie_rtol for cosine distances; the rule does not
depend on the label otherwise. Genuine float32-level differences (~1e-7 relative) are far above it.
Counts are kept per candidate group so global and within-position tasks follow from one pass:
  top-1 credit = 1/(1 + ties) if closer == 0 else 0      (uniform random tie-breaking, in expectation)
  rank         = 1 + closer + ties/2                     (expected rank under random tie-breaking)
"""

from __future__ import annotations

import numpy as np
import torch

METRICS = ("euclidean", "cosine", "whitened")


class RefAccumulator:
    def __init__(self, n_cand: int, n_layers: int, G: int, d: int, n_ref: int, nested: list[int],
                 nested_layers: list[int]):
        self.n_cand, self.L, self.G, self.d, self.n_ref = n_cand, n_layers, G, d, n_ref
        self.sums = np.zeros((n_cand, n_layers, G * d), dtype=np.float64)
        self.count = np.zeros(n_cand, dtype=np.int64)
        self.second = np.zeros((n_layers, d, d), dtype=np.float64)   # sum over rows of h h^T
        self.nested = [n for n in sorted(nested) if n < n_ref]
        self.nested_layers = list(nested_layers)
        self.snap = {n: np.zeros((n_cand, len(self.nested_layers), G * d), dtype=np.float32) for n in self.nested}

    def update(self, local_idx: np.ndarray, H: torch.Tensor) -> None:
        """H: (B, L, G, d) float32 for candidates local_idx, same seed."""
        Hd = H.double()
        flat = Hd.reshape(Hd.shape[0], self.L, -1).cpu().numpy()
        assert len(np.unique(local_idx)) == len(local_idx)
        self.sums[local_idx] += flat
        self.count[local_idx] += 1
        rows = Hd.permute(1, 0, 2, 3).reshape(self.L, -1, self.d)          # (L, B*G, d)
        self.second += torch.bmm(rows.transpose(1, 2), rows).cpu().numpy()

    def after_seed(self, n_done: int) -> None:
        """Call after all candidates of this shard have seen n_done seeds."""
        if n_done in self.snap:
            assert (self.count == n_done).all()
            self.snap[n_done][:] = (self.sums[:, self.nested_layers] / n_done).astype(np.float32)

    def finalize(self) -> dict:
        assert (self.count == self.n_ref).all(), "every candidate must see every reference seed once"
        mean = self.sums / self.n_ref                                       # float64
        rows = mean.reshape(self.n_cand, self.L, self.G, self.d).transpose(1, 0, 2, 3).reshape(self.L, -1, self.d)
        mumu = np.einsum("lnd,lne->lde", rows, rows)
        return dict(centroids=mean.astype(np.float32), count=self.count.copy(), second=self.second,
                    mumu=mumu, nested={n: v for n, v in self.snap.items()})


def oas_shrinkage(S: np.ndarray, n: int) -> float:
    p = S.shape[0]
    tr, tr2 = np.trace(S), np.trace(S @ S)
    num = (1 - 2 / p) * tr2 + tr ** 2
    den = (n + 1 - 2 / p) * (tr2 - tr ** 2 / p)
    return float(min(1.0, num / den)) if den > 0 else 1.0


def whitening(second: np.ndarray, mumu: np.ndarray, K: int, G: int, N: int, min_shrinkage: float) -> dict:
    """Per-layer W = Sigma^{-1/2} from the within-prompt-and-position residual channel covariance."""
    L, d, _ = second.shape
    n = K * G * (N - 1)
    Ws, info = [], []
    for l in range(L):
        S = (second[l] - N * mumu[l]) / n
        S = 0.5 * (S + S.T)
        ev = np.linalg.eigvalsh(S)
        rho = max(oas_shrinkage(S, n), min_shrinkage)
        mu = np.trace(S) / d
        Sig = (1 - rho) * S + rho * mu * np.eye(d)
        w, Q = np.linalg.eigh(Sig)
        Ws.append((Q / np.sqrt(w)) @ Q.T)
        tol = ev.max() * d * np.finfo(np.float32).eps
        info.append(dict(layer=l, trace=float(np.trace(S)), rho=rho, eig_max=float(ev.max()),
                         eig_min=float(ev.min()), numerical_rank=int((ev > tol).sum()),
                         cond_regularized=float(w.max() / w.min())))
    return dict(W=np.stack(Ws).astype(np.float64), info=info, n_eff=n)


class Scorer:
    """Exact distances from test observations to every candidate centroid, in chunks."""

    def __init__(self, centroids: np.ndarray, groups: np.ndarray, n_groups: int, G: int, d: int,
                 W: np.ndarray | None, metrics=METRICS, device="cpu", chunk: int = 256, tie_rtol: float = 1e-10,
                 keep_distances: bool = False):
        self.C = centroids                            # (K, L, G*d) float32 (np or memmap)
        self.K, self.L = centroids.shape[:2]
        self.groups = torch.as_tensor(groups, dtype=torch.long)
        self.n_groups, self.G, self.d = n_groups, G, d
        self.metrics = [m for m in metrics if m != "whitened" or W is not None]
        self.device, self.chunk, self.tie_rtol = device, chunk, tie_rtol
        self.W = None if W is None else torch.as_tensor(W, dtype=torch.float64, device=device)
        self.keep = keep_distances
        self._cache = None
        if self.K <= 4 * chunk:                       # small candidate sets: keep everything on device
            self._cache = [self._prep(0, self.K)]

    def _prep(self, a: int, b: int) -> dict:
        c = torch.as_tensor(np.array(self.C[a:b]), device=self.device).double()   # (k, L, D)
        out = dict(a=a, b=b, c=c, cn2=(c ** 2).sum(-1))
        if "whitened" in self.metrics:
            cw = self._whiten(c)
            out.update(cw=cw, cwn2=(cw ** 2).sum(-1))
        return out

    def _whiten(self, x: torch.Tensor) -> torch.Tensor:
        n, L, _ = x.shape
        xr = x.reshape(n, L, self.G, self.d)
        return torch.einsum("nlgd,lde->nlge", xr, self.W).reshape(n, L, -1)

    def _chunks(self):
        if self._cache is not None:
            yield from self._cache
        else:
            for a in range(0, self.K, self.chunk):
                yield self._prep(a, min(self.K, a + self.chunk))

    def _dist(self, q: dict, ch: dict) -> dict:
        out = {}
        dot = torch.einsum("qld,kld->qlk", q["h"], ch["c"])
        if "euclidean" in self.metrics:
            out["euclidean"] = (q["hn2"][:, :, None] - 2 * dot + ch["cn2"].T[None]).clamp_min(0)
        if "cosine" in self.metrics:
            out["cosine"] = 1 - dot / (q["hn2"].sqrt()[:, :, None] * ch["cn2"].T.sqrt()[None])
        if "whitened" in self.metrics:
            dw = torch.einsum("qld,kld->qlk", q["hw"], ch["cw"])
            out["whitened"] = (q["hwn2"][:, :, None] - 2 * dw + ch["cwn2"].T[None]).clamp_min(0)
        return out

    def score(self, H: torch.Tensor, true_idx: np.ndarray) -> dict:
        """H: (Q, L, G, d) observations; true_idx: (Q,) candidate index of each observation."""
        Q = H.shape[0]
        h = H.reshape(Q, self.L, -1).double().to(self.device)
        q = dict(h=h, hn2=(h ** 2).sum(-1))
        if "whitened" in self.metrics:
            q["hw"] = self._whiten(h)
            q["hwn2"] = (q["hw"] ** 2).sum(-1)
        true_idx = torch.as_tensor(true_idx, dtype=torch.long)
        # pass 1: distance to the true centroid
        own = self._prep_rows(true_idx)
        dtrue = {m: v for m, v in self._dist_rows(q, own).items()}            # (Q, L)
        scale = {}
        for m in self.metrics:
            if m == "euclidean":
                scale[m] = q["hn2"] + own["cn2"]
            elif m == "whitened":
                scale[m] = q["hwn2"] + own["cwn2"]
            else:
                scale[m] = torch.ones_like(dtrue[m])
        M = len(self.metrics)
        closer = torch.zeros((Q, self.L, M, self.n_groups), dtype=torch.int64, device=self.device)
        ties = torch.zeros_like(closer)
        dists = [] if self.keep else None
        g_all = self.groups.to(self.device)
        for ch in self._chunks():
            D = self._dist(q, ch)
            gi = g_all[ch["a"]:ch["b"]]
            idx = torch.arange(ch["a"], ch["b"], device=self.device)
            self_mask = (idx[None, :] == true_idx.to(self.device)[:, None])[:, None, :]      # (Q, 1, k)
            if self.keep:
                dists.append(torch.stack([D[m] for m in self.metrics], 2).float().cpu())
            for mi, m in enumerate(self.metrics):
                dt = dtrue[m][:, :, None]
                tol = self.tie_rtol * scale[m][:, :, None]
                c = (D[m] < dt - tol) & ~self_mask
                t = ((D[m] - dt).abs() <= tol) & ~self_mask
                closer[:, :, mi].index_add_(2, gi, c.long())
                ties[:, :, mi].index_add_(2, gi, t.long())
        res = dict(closer=closer.cpu().numpy().astype(np.int32), ties=ties.cpu().numpy().astype(np.int32),
                   d_true=torch.stack([dtrue[m] for m in self.metrics], 2).cpu().numpy())
        if self.keep:
            res["distances"] = torch.cat(dists, -1).numpy()                     # (Q, L, M, K)
        return res

    def _prep_rows(self, idx: torch.Tensor) -> dict:
        c = torch.as_tensor(np.array(self.C[idx.numpy()]), device=self.device).double()
        out = dict(c=c, cn2=(c ** 2).sum(-1))
        if "whitened" in self.metrics:
            out["cw"] = self._whiten(c)
            out["cwn2"] = (out["cw"] ** 2).sum(-1)
        return out

    def _dist_rows(self, q: dict, own: dict) -> dict:
        """Distance of observation i to centroid i, with the same arithmetic as _dist."""
        out = {}
        dot = (q["h"] * own["c"]).sum(-1)
        if "euclidean" in self.metrics:
            out["euclidean"] = (q["hn2"] - 2 * dot + own["cn2"]).clamp_min(0)
        if "cosine" in self.metrics:
            out["cosine"] = 1 - dot / (q["hn2"].sqrt() * own["cn2"].sqrt())
        if "whitened" in self.metrics:
            dw = (q["hw"] * own["cw"]).sum(-1)
            out["whitened"] = (q["hwn2"] - 2 * dw + own["cwn2"]).clamp_min(0)
        return out


# ----------------------------------------------------------------------------- metrics from counts

def credit_and_rank(closer: np.ndarray, ties: np.ndarray):
    acc = np.where(closer == 0, 1.0 / (1.0 + ties), 0.0)
    rank = 1.0 + closer + ties / 2.0
    return acc, rank


def summarize(closer: np.ndarray, ties: np.ndarray, true_k: np.ndarray, true_g: np.ndarray, counts: np.ndarray):
    """closer/ties: (Q, L, M, n_groups). Returns per-(L, M) global and within-position metrics.

    Global task: all K candidates; balanced accuracy = mean over candidates of the per-candidate mean.
    Within-position task j: candidates {p} u mutants(j) (chance 1/(1+n_j)); base queries enter every task.
    """
    Q, L, M, NG = closer.shape
    gc, gt = closer.sum(-1), ties.sum(-1)
    acc, rank = credit_and_rank(gc, gt)                                 # (Q, L, M)
    K = int(1 + counts.sum())
    uniq = np.unique(true_k)
    per_cand = np.stack([acc[true_k == k].mean(0) for k in uniq])       # (n_cand_seen, L, M)
    base = true_k == 0
    out = dict(balanced_acc=per_cand.mean(0), acc=acc.mean(0), chance=1.0 / K,
               mean_rank=rank.mean(0), median_rank=np.median(rank, 0), mrr=(1.0 / rank).mean(0),
               base_acc=acc[base].mean(0) if base.any() else None,
               base_mean_rank=rank[base].mean(0) if base.any() else None,
               n_queries=Q, n_candidates_seen=len(uniq), K=K)
    # within-position tasks
    within = np.zeros((NG - 1, L, M))
    for j in range(1, NG):
        sel = (true_g == j) | base
        c = closer[sel][..., j] + closer[sel][..., 0]
        t = ties[sel][..., j] + ties[sel][..., 0]
        a, _ = credit_and_rank(c, t)
        ks = true_k[sel]
        within[j - 1] = np.stack([a[ks == k].mean(0) for k in np.unique(ks)]).mean(0)
    out["within_position_acc"] = within.mean(0)
    out["within_position_acc_by_position"] = within
    out["within_chance"] = float(np.mean(1.0 / (1.0 + counts)))
    return out
