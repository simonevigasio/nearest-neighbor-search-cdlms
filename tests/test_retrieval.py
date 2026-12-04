import numpy as np
import torch

from elfrank.prompts import Candidates
from elfrank.retrieval import RefAccumulator, Scorer, summarize, whitening


def brute(h, C, W, metric):
    if metric == "euclidean":
        return ((h[:, None] - C[None]) ** 2).sum(-1)
    if metric == "cosine":
        return 1 - (h[:, None] * C[None]).sum(-1) / (np.linalg.norm(h, axis=-1)[:, None] * np.linalg.norm(C, axis=-1)[None])
    G, d = W.shape[0], W.shape[-1]
    raise NotImplementedError


def test_scorer_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    K, L, G, d, Q = 23, 2, 3, 4, 17
    C = rng.standard_normal((K, L, G * d)).astype(np.float32)
    C[5] = C[3]                                   # exact duplicate centroid -> ties
    groups = np.array([0] + [1 + (k - 1) // 4 for k in range(1, K)])
    W = np.stack([np.linalg.qr(rng.standard_normal((d, d)))[0] * 0.5 for _ in range(L)])
    H = rng.standard_normal((Q, L, G, d)).astype(np.float32)
    true = rng.integers(0, K, Q)
    true[:3] = 3                                  # queries whose true centroid has a twin
    for chunk in (4, 1000):
        sc = Scorer(C, groups, groups.max() + 1, G, d, W, device="cpu", chunk=chunk, keep_distances=True)
        r = sc.score(torch.from_numpy(H), true)
        h = H.reshape(Q, L, -1).astype(np.float64)
        Cd = C.astype(np.float64)
        hw = np.einsum("qlgd,lde->qlge", H.astype(np.float64), W).reshape(Q, L, -1)
        Cw = np.einsum("klgd,lde->klge", Cd.reshape(K, L, G, d), W).reshape(K, L, -1)
        for mi, m in enumerate(sc.metrics):
            for l in range(L):
                if m == "whitened":
                    D = ((hw[:, l][:, None] - Cw[:, l][None]) ** 2).sum(-1)
                else:
                    D = brute(h[:, l], Cd[:, l], None, m)
                assert np.allclose(r["distances"][:, l, mi], D, rtol=1e-5, atol=1e-5)
                for q in range(Q):
                    dt = D[q, true[q]]
                    others = np.arange(K) != true[q]
                    closer = (D[q] < dt - 1e-9) & others
                    tie = (np.abs(D[q] - dt) <= 1e-9) & others
                    for g in range(groups.max() + 1):
                        assert r["closer"][q, l, mi, g] == closer[groups == g].sum()
                        assert r["ties"][q, l, mi, g] == tie[groups == g].sum()
        assert (r["ties"][:3].sum(-1) >= 1).all()   # the duplicate is detected as a tie


def test_summarize_tie_credit_and_within_position():
    counts = np.array([2, 2])
    # 1 layer, 1 metric, groups: base, pos1 (k=1,2), pos2 (k=3,4)
    closer = np.zeros((5, 1, 1, 3), int)
    ties = np.zeros_like(closer)
    ties[1, 0, 0, 1] = 1                            # query of k=1 tied with one candidate of its group
    closer[2, 0, 0, 2] = 1                          # query of k=2 beaten by a candidate at position 2
    s = summarize(closer, ties, np.arange(5), np.array([0, 1, 1, 2, 2]), counts)
    assert np.isclose(s["balanced_acc"][0, 0], (1 + 0.5 + 0 + 1 + 1) / 5)
    assert np.isclose(s["within_position_acc"][0, 0], ((1 + 0.5 + 1) / 3 + 1) / 2)


def test_reference_accumulator_covariance():
    rng = np.random.default_rng(1)
    K, N, L, G, d = 3, 6, 1, 2, 4
    acc = RefAccumulator(K, L, G, d, N, [2], [0])
    X = rng.standard_normal((N, K, L, G, d))
    for i in range(N):
        acc.update(np.arange(K), torch.from_numpy(X[i]).float())
        acc.after_seed(i + 1)
    r = acc.finalize()
    Xf = X.astype(np.float32).astype(np.float64)
    mu = Xf.mean(0)
    res = (Xf - mu).reshape(-1, d)
    S = res.T @ res / (K * G * (N - 1))
    w = whitening(r["second"], r["mumu"], K, G, N, 0.0)
    Sig = np.linalg.inv(w["W"][0] @ w["W"][0])
    rho = w["info"][0]["rho"]
    assert np.allclose(Sig, (1 - rho) * S + rho * np.trace(S) / d * np.eye(d), atol=1e-8)
    assert np.allclose(r["nested"][2][:, 0], Xf[:2].mean(0).reshape(K, -1), atol=1e-6)


def test_candidates_one_token_edits():
    base = np.arange(3, 40)
    tok = type("T", (), {"all_special_ids": [0, 1, 2], "__len__": lambda s: 32100,
                         "convert_tokens_to_ids": lambda s, t: 32000 + int(t[10:-1])})()
    c = Candidates.build(base, tok, "pilot", seed=0, n_positions=3, n_replacements=4)
    assert len(c) == 13
    ids = c.ids(np.arange(len(c)))
    assert (ids[0] == base).all()
    diffs = (ids != base).sum(1)
    assert diffs[0] == 0 and (diffs[1:] == 1).all()
    assert len({tuple(r) for r in ids}) == len(c)
    assert ids.max() < 32000 and ids.min() >= 3
    assert (c.groups(np.arange(13)) == np.array([0] + [1] * 4 + [2] * 4 + [3] * 4)).all()
