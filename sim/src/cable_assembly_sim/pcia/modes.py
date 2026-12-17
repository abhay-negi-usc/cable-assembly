"""Contact modes by the paper's constraint-cone descriptor + HDBSCAN (RCIM paper Sec. 5.4; the reproduce package's
simmap_study/mode_methods/contact_cone_modes.py, method 1a), unchanged but for the inputs:

Per contact row (|F| > deadband): its unit screw s = [f, tau / ell] / |.|, ell = the data's median |tau| / |F|; its
`knb` nearest contact rows in pose (mm + `lev` mm/deg); descriptor = [mean screw (6, keeps the push's sign), second
moment (21: its rank = the number of active constraints)]. HDBSCAN (min cluster max(30, 0.5 %), min samples 10) on
an `n_sub` subsample, the rest by kNN (10); stability = ARI between three subsamples. No labels, k from density.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.neighbors import KNeighborsClassifier

IU = np.triu_indices(6)
WOFF = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))


def descriptors(P, W, lev=0.52, knb=30, ell=None):
    """P (n, 6: mm, deg), W (n, 6: N, N m) contact rows -> (D (n, 27), rank (n,), ell)."""
    F = np.linalg.norm(W[:, :3], axis=1)
    tq = np.linalg.norm(W[:, 3:], axis=1)
    ell = float(ell) if ell else float(np.median(tq / np.maximum(F, 1e-9)))
    s = np.c_[W[:, :3], W[:, 3:] / ell]
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    pf = np.c_[P[:, :3], P[:, 3:] * lev]
    _, nb = cKDTree(pf).query(pf, k=knb)
    S = s[nb]
    m = S.mean(1)
    M = np.einsum("nki,nkj->nij", S, S) / knb
    ev = np.linalg.eigvalsh(M)[:, ::-1]
    rank = (ev / ev[:, :1] > 0.1).sum(1)
    return np.c_[m, M[:, IU[0], IU[1]] * WOFF], rank, ell


def mix_pose(D, P, lev=0.52, w=0.0):
    """The paper's --pose-weight: standardised descriptor and pose features, mixed (1 - w) : w (w = 0: D as it is)."""
    if w <= 0:
        return D
    pf = np.c_[P[:, :3], P[:, 3:] * lev]
    Zd = (D - D.mean(0)) / np.maximum(D.std(0), 1e-9) / np.sqrt(D.shape[1])
    Zp = (pf - pf.mean(0)) / np.maximum(pf.std(0), 1e-9) / np.sqrt(pf.shape[1])
    return np.c_[(1 - w) * Zd, w * Zp]


def cluster(D, n_sub=30_000, seed=0, runs=3, min_samples=10, mcs_frac=0.005):
    """HDBSCAN on subsamples of D, the rest by kNN. -> (labels of run 0, k, noise share, [k per run], ARIs).
    Defaults are the paper's (min_samples 10, min cluster size 0.5%). On the pooled USB sweeps, min_samples 30 gives a
    stable 5-mode partition (ARI 0.98-0.99; docs/pcia_notes/modes.md task 2); 5-10 resolves the face's continuum into
    5-29 modes that change between subsamples."""

    def fit(sd):
        idx = np.random.default_rng(sd).choice(len(D), min(n_sub, len(D)), replace=False)
        h = HDBSCAN(min_cluster_size=max(30, int(mcs_frac * len(idx))), min_samples=min_samples).fit(D[idx])
        ok = h.labels_ >= 0
        if ok.sum() < 10 or h.labels_.max() < 0:
            return np.zeros(len(D), int), 1, float((~ok).mean())
        kn = KNeighborsClassifier(10).fit(D[idx][ok], h.labels_[ok])
        return kn.predict(D), int(h.labels_.max() + 1), float((~ok).mean())

    res = [fit(seed + r) for r in range(runs)]
    lab, k, noise = res[0]
    stab = [float(ari(res[i][0], res[j][0])) for i in range(runs) for j in range(i + 1, runs)]
    # Order modes by share (c0 the largest), as the paper numbers them.
    order = np.argsort(-np.bincount(lab, minlength=k))
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return remap[lab], k, noise, [r[1] for r in res], stab
