"""Stability of the contact-mode clustering (workstream "modes", task 2): is the pooled result's instability the
contacts' continuum or the clustering's parameters?

Works on a saved clustering run of scripts/pcia_usb_modes.py (its modes.npz: the 27-d cone descriptor, the pose, the
region, the labels), so no sweep is reloaded; or, with --sweeps, recomputes the descriptors for another number of
clustered rows (--rows; same thinning and subsampling as pcia_usb_modes.py).

Per configuration of HDBSCAN (min cluster size, min samples, subsample size, selection method) it runs `runs`
subsamples (seeds seed .. seed + runs - 1, exactly as pcia.modes.cluster: the defaults reproduce it), assigns the rest
by kNN, and reports k per run, the noise share, the pairwise ARI, a refinement score (is one run a coarsening of the
other? max of the two homogeneities: high with a low ARI = the same structure at another resolution), and the NMI with
the geometric region (seated / in the opening / face / panel). A fixed-k check (k-means, k = 2..12, same subsamples)
tells whether any partition of the descriptor is stable at all.

    ./run_usb.sh python scripts/pcia_usb_modes_stability.py --modes logs/pcia/modes_all --out logs/pcia/modes_stab
"""

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import homogeneity_score, normalized_mutual_info_score as nmi
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cable_assembly_sim.pcia.modes import descriptors, mix_pose  # noqa: E402

G = {}  # the descriptor and region, shared with the worker processes (fork)


def hdb_run(D, n_sub, seed, mcs, ms, method):
    idx = np.random.default_rng(seed).choice(len(D), min(n_sub, len(D)), replace=False)
    h = HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_method=method).fit(D[idx])
    ok = h.labels_ >= 0
    if ok.sum() < 10 or h.labels_.max() < 0:
        return np.zeros(len(D), int), 1, float((~ok).mean())
    kn = KNeighborsClassifier(10).fit(D[idx][ok], h.labels_[ok])
    return kn.predict(D), int(h.labels_.max() + 1), float((~ok).mean())


def summarise(labs, ks, noises, ref, region):
    pairs = list(itertools.combinations(range(len(labs)), 2))
    a = [float(ari(labs[i], labs[j])) for i, j in pairs]
    refi = [float(max(homogeneity_score(labs[i], labs[j]), homogeneity_score(labs[j], labs[i]))) for i, j in pairs]
    out = dict(k_runs=ks, noise=[round(x, 3) for x in noises], ari_pairs=[round(x, 3) for x in a],
               ari_mean=float(np.mean(a)), ari_min=float(np.min(a)), refine_mean=float(np.mean(refi)),
               refine_min=float(np.min(refi)),
               ari_vs_ref=[round(float(ari(ref, l)), 3) for l in labs],
               nmi_region=[round(float(nmi(region, l)), 3) for l in labs])
    # Where the seated rows go: the share of seated rows in modes that are mostly seated (> 50 %), per run.
    seat = region == 0
    sep = []
    for l in labs:
        k = l.max() + 1
        maj = np.array([(region[l == m] == 0).mean() if (l == m).any() else 0 for m in range(k)])
        sep.append(round(float(np.isin(l[seat], np.flatnonzero(maj > 0.5)).mean()), 3))
    out["seated_in_seated_modes"] = sep
    return out


def job_hdb(cfg):
    D, ref, region = G["D"], G["ref"], G["region"]
    t0 = time.time()
    n_sub, mcs_frac, ms, method = cfg["n_sub"], cfg["mcs_frac"], cfg["ms"], cfg["method"]
    mcs = max(30, int(mcs_frac * min(n_sub, len(D))))
    res = [hdb_run(D, n_sub, G["seed"] + r, mcs, ms, method) for r in range(G["runs"])]
    out = summarise([r[0] for r in res], [r[1] for r in res], [r[2] for r in res], ref, region)
    out.update(cfg, mcs=mcs, secs=round(time.time() - t0, 1))
    return out


def job_km(k):
    D, ref, region = G["D"], G["ref"], G["region"]
    t0 = time.time()
    labs = []
    for r in range(G["runs"]):
        idx = np.random.default_rng(G["seed"] + r).choice(len(D), min(30_000, len(D)), replace=False)
        km = KMeans(k, n_init=4, random_state=G["seed"] + r).fit(D[idx])
        labs.append(km.predict(D))
    out = summarise(labs, [k] * len(labs), [0.0] * len(labs), ref, region)
    out.update(method="kmeans", k=k, secs=round(time.time() - t0, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="logs/pcia/modes_all", help="a pcia_usb_modes.py output directory")
    ap.add_argument("--sweeps", default=None, help="recompute descriptors from these sweeps instead (with --rows)")
    ap.add_argument("--glob", default="*_b0.npz")
    ap.add_argument("--rows", type=int, default=150_000)
    ap.add_argument("--deadband", type=float, default=0.75)
    ap.add_argument("--pose_weight", type=float, default=None, help="default: the run's own")
    ap.add_argument("--n_sub", type=int, nargs="+", default=[30_000])
    ap.add_argument("--mcs_frac", type=float, nargs="+", default=[0.005], help="min cluster size / n_sub (>= 30)")
    ap.add_argument("--ms", type=int, nargs="+", default=[10], help="HDBSCAN min_samples")
    ap.add_argument("--method", nargs="+", default=["eom"], help="cluster_selection_method: eom, leaf")
    ap.add_argument("--kmeans", type=int, nargs="*", default=[], help="fixed-k check: these k")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="stab")
    ap.add_argument("--within", type=int, default=None,
                    help="only the rows of this mode of --modes (second-level clustering, e.g. inside the face mode)")
    ap.add_argument("--ref", default=None, help="reference labels for 'vs ref' (a modes dir; default: --modes)")
    ap.add_argument("--save", default=None, help="re-cluster with the (single) configuration given and write a modes "
                    "directory here (modes.npz / modes.json / figures, as pcia_usb_modes.py), from --modes' arrays")
    ap.add_argument("--out", default="logs/pcia/modes_stab")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    info = json.load(open(os.path.join(a.modes, "modes.json")))
    z = np.load(os.path.join(a.modes, "modes.npz"))
    w = info.get("pose_weight", 0.0) if a.pose_weight is None else a.pose_weight
    if a.sweeps:
        D, P, region, ref = from_sweeps(a)
    else:
        D, P, region, ref = z["descriptor"].astype(np.float64), z["pose"].astype(np.float64), z["region"], z["labels"]
    if a.ref:
        ref = np.load(os.path.join(a.ref, "modes.npz"))["labels"]
    if a.within is not None:
        keep = z["labels"] == a.within
        D, P, region, ref = D[keep], P[keep], region[keep], ref[keep]
        print(f"within mode c{a.within} of {a.modes}: {keep.sum()} rows", flush=True)
    G.update(D=mix_pose(D, P, 0.52, w), ref=ref, region=region, runs=a.runs, seed=a.seed)
    cfgs = [dict(n_sub=n, mcs_frac=f, ms=m, method=me)
            for n, f, m, me in itertools.product(a.n_sub, a.mcs_frac, a.ms, a.method)]
    if a.save:
        return save(a, z, info, G["D"], w, cfgs[0])
    print(f"{len(D)} rows, pose weight {w}; {len(cfgs)} HDBSCAN configs x {a.runs} runs, k-means {a.kmeans}",
          flush=True)
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job_hdb, cfgs):
            results.append(r)
            print(f"  n_sub {r['n_sub']}, mcs {r['mcs']} ({r['mcs_frac']}), ms {r['ms']}, {r['method']}: k {r['k_runs']},"
                  f" noise {np.mean(r['noise']):.2f}, ARI mean {r['ari_mean']:.2f} min {r['ari_min']:.2f}, refine "
                  f"{r['refine_mean']:.2f}, vs ref {r['ari_vs_ref']}, NMI region {r['nmi_region']}, seated sep "
                  f"{r['seated_in_seated_modes']} ({r['secs']:.0f} s)", flush=True)
        for r in ex.map(job_km, a.kmeans):
            results.append(r)
            print(f"  k-means k {r['k']}: ARI mean {r['ari_mean']:.2f} min {r['ari_min']:.2f}, refine "
                  f"{r['refine_mean']:.2f}, NMI region {np.mean(r['nmi_region']):.2f} ({r['secs']:.0f} s)", flush=True)
    res = dict(modes=a.modes, sweeps=a.sweeps, rows=len(D), pose_weight=w, runs=a.runs, seed=a.seed, results=results,
               secs=time.time() - t0)
    path = os.path.join(a.out, f"{a.tag}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"done ({time.time() - t0:.0f} s) -> {path}", flush=True)


def save(a, z, info, Dm, w, cfg):
    """Re-cluster (pcia_usb_modes.py's cluster with these parameters, `runs` runs) and write a modes directory."""
    from pcia_usb_modes import REGIONS, cluster, figures

    os.makedirs(a.save, exist_ok=True)
    lab, k, noise, k_runs, stab = cluster(Dm, cfg["n_sub"], a.seed, a.runs, cfg["mcs_frac"], cfg["ms"], cfg["method"])
    reg, rank, Wc, f_sock, tip = z["region"], z["rank"], z["wrench"].astype(np.float64), z["f_socket"], z["tip"]
    tilt, src = z["tilt"], z["src"]
    names = info["files"]
    modes = []
    for m in range(k):
        s = lab == m
        fd = f_sock[s] / np.maximum(np.linalg.norm(f_sock[s], axis=1, keepdims=True), 1e-9)
        md = fd.mean(0)
        tq = Wc[s, 3:] / np.maximum(np.linalg.norm(Wc[s, 3:], axis=1, keepdims=True), 1e-12)
        fp = Wc[s, :3] / np.maximum(np.linalg.norm(Wc[s, :3], axis=1, keepdims=True), 1e-12)
        modes.append(dict(
            mode=f"c{m}", share=float(s.mean()), n=int(s.sum()), rank_mean=float(rank[s].mean()),
            force_median_N=float(np.median(np.linalg.norm(Wc[s, :3], axis=1))),
            force_dir_socket=np.round(md / max(np.linalg.norm(md), 1e-9), 3).tolist(),
            force_dir_coherence=float(np.linalg.norm(md)),
            force_dir_plug=np.round(fp.mean(0), 3).tolist(), torque_dir_plug=np.round(tq.mean(0), 3).tolist(),
            seated_share=float((reg[s] == 0).mean()),
            tip_mean_mm=np.round(tip[s].mean(0), 2).tolist(), tip_sd_mm=np.round(tip[s].std(0), 2).tolist(),
            tilt_median_deg=float(np.median(tilt[s])),
            region={REGIONS[r]: round(float((reg[s] == r).mean()), 3) for r in range(4)},
            sources={names[i]: round(float((src[s] == i).mean()), 3) for i in range(len(names))}))
    res = dict(info, k=k, k_runs=k_runs, noise=noise, stability_ari=stab, pose_weight=w,
               cluster_params=dict(cfg, runs=a.runs), reclustered_from=a.modes, modes=modes,
               hand=dict(note="not recomputed (see the source run)"))
    json.dump(res, open(os.path.join(a.save, "modes.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.save, "modes.npz"), **{kk: z[kk] for kk in z.files if kk != "labels"},
                        labels=lab)
    print(f"k = {k} (runs {k_runs}), noise {noise:.2f}, stability {np.round(stab, 3).tolist()}", flush=True)
    for r in modes:
        print(f"  {r['mode']}: {r['share']:.1%}, rank {r['rank_mean']:.2f}, |F| {r['force_median_N']:.2f} N, F dir "
              f"(socket) {r['force_dir_socket']} ({r['force_dir_coherence']:.2f}), F dir (plug) {r['force_dir_plug']}, "
              f"tau dir {r['torque_dir_plug']}, tip {r['tip_mean_mm']}, tilt {r['tilt_median_deg']:.1f}, "
              f"region {r['region']}", flush=True)
    figures(a.save, res, lab, Dm, tip, f_sock, reg, a.seed)
    print(f"-> {a.save}", flush=True)


def from_sweeps(a):
    """pcia_usb_modes.py's thinning, subsampling and descriptor, for another number of rows."""
    import glob

    from pcia_usb_modes import TIP_DEPTH, load, region as region_of, rotvec_to_R

    paths = sorted(glob.glob(os.path.join(a.sweeps, a.glob)))
    X, cols, _ = load(paths)
    c = {k: i for i, k in enumerate(cols)}
    W = X[:, c["wx"]:c["wx"] + 6]
    F = np.linalg.norm(W[:, :3], axis=1)
    idx = np.flatnonzero(F > a.deadband)
    P = X[idx, c["x"]:c["x"] + 6].astype(np.float64)
    u = W[idx, :3] / np.maximum(F[idx, None], 1e-9)
    q = np.c_[np.round(P[:, :3] / 0.1), np.round(P[:, 3:] / 0.1), np.round(u / 0.05)]
    _, first = np.unique(q.astype(np.int64), axis=0, return_index=True)
    idx = np.sort(idx[first])
    rng = np.random.default_rng(a.seed)
    if len(idx) > a.rows:
        idx = np.sort(rng.choice(idx, a.rows, replace=False))
    P, Wc, seated = X[idx, c["x"]:c["x"] + 6].astype(np.float64), X[idx, c["wx"]:c["wx"] + 6].astype(np.float64), \
        X[idx, c["seated"]]
    del X
    R = rotvec_to_R(P[:, 3:])
    tip = P[:, :3] - R[:, :, 2] * TIP_DEPTH
    D, _, _ = descriptors(P, Wc, 0.52, 30)
    return D, P, region_of(tip, seated), np.zeros(len(idx), int)


if __name__ == "__main__":
    main()
