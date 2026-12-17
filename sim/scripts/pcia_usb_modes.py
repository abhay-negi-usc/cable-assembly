"""Contact modes of the cable-held USB-A insertion from the simulated sweeps (scripts/pcia_usb_sweeps.py), by the
RCIM paper's method (cable_assembly_sim.pcia.modes): wrench-direction cone descriptor + HDBSCAN, no labels.

Clusters the TRUE contact wrench on the plug (plug frame), as the paper clusters its simulated contact resultant.
Then, for interpretation only (the paper's evaluation-only semantic labels): each mode's geometric region (seated,
in the opening, on the housing face, on the panel), the tip's position, tilt, force direction in the socket frame,
which sweeps reach it, and the cable's stiffness there. A second clustering on the wrench the robot would measure
(the hand's, plus the env's sensor noise and bias) shows how much of the structure survives the cable and the noise.

    ./run_usb.sh python scripts/pcia_usb_modes.py [--sweeps DIR] [--deadband 0.75] [--out DIR]
"""

import argparse
import glob
import json
import os
import time

import numpy as np

from cable_assembly_sim.pcia.modes import cluster as cluster_default, descriptors, mix_pose

SWEEPS = "/media/rp/Elements1/abhay_ws/cable-assembly/pcia/usb_sweeps"
# Heights in the socket frame [mm] (newton_usb.model).
TIP_DEPTH, FACE_Z, SHELL_TOP_Z, PANEL_TOP_Z, PLATE_R = 4.837, 6.2, 5.54, 4.90, 11.6
PLUG_HALF, PLUG_DY = (6.0, 2.25), 0.456
REGIONS = ["seated", "in_opening", "face", "panel"]


def cluster(D, n_sub=30_000, seed=0, runs=3, mcs_frac=0.005, min_samples=10, method="eom"):
    """pcia.modes.cluster with HDBSCAN's parameters exposed (defaults: exactly pcia.modes.cluster)."""
    if (mcs_frac, min_samples, method) == (0.005, 10, "eom"):
        return cluster_default(D, n_sub, seed, runs)
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score as ari
    from sklearn.neighbors import KNeighborsClassifier

    def fit(sd):
        idx = np.random.default_rng(sd).choice(len(D), min(n_sub, len(D)), replace=False)
        h = HDBSCAN(min_cluster_size=max(30, int(mcs_frac * len(idx))), min_samples=min_samples,
                    cluster_selection_method=method).fit(D[idx])
        ok = h.labels_ >= 0
        if ok.sum() < 10 or h.labels_.max() < 0:
            return np.zeros(len(D), int), 1, float((~ok).mean())
        kn = KNeighborsClassifier(10).fit(D[idx][ok], h.labels_[ok])
        return kn.predict(D), int(h.labels_.max() + 1), float((~ok).mean())

    res = [fit(seed + r) for r in range(runs)]
    lab, k, noise = res[0]
    stab = [float(ari(res[i][0], res[j][0])) for i in range(runs) for j in range(i + 1, runs)]
    order = np.argsort(-np.bincount(lab, minlength=k))
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return remap[lab], k, noise, [r[1] for r in res], stab


def rotvec_to_R(rv_deg):
    th = np.deg2rad(np.linalg.norm(rv_deg, axis=1))
    k = rv_deg / np.maximum(np.linalg.norm(rv_deg, axis=1, keepdims=True), 1e-12)
    K = np.zeros((len(k), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(0, 2, 1)
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * K @ K


def load(paths):
    """Rows of every file, on the columns they all have (later sweeps added some), and each row's file index."""
    cols_of = [list(np.load(p)["cols"]) for p in paths]
    cols = [c for c in cols_of[0] if all(c in cc for cc in cols_of)]
    parts, srcs = [], []
    for i, p in enumerate(paths):
        X = np.load(p)["rows"]
        parts.append(X[:, [cols_of[i].index(c) for c in cols]])
        srcs.append(np.full(len(X), i, np.int16))
    return np.concatenate(parts), cols, np.concatenate(srcs)


def region(tip, seated):
    r = np.hypot(tip[:, 0], tip[:, 1] - PLUG_DY)
    reg = np.full(len(tip), 1)  # in_opening
    reg[tip[:, 2] > SHELL_TOP_Z] = 2  # face
    reg[(tip[:, 2] < FACE_Z - 1.2) & (r > 10.5)] = 3  # panel
    reg[seated > 0.5] = 0
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default=SWEEPS)
    ap.add_argument("--glob", default="*.npz")
    ap.add_argument("--deadband", type=float, default=0.75, help="[N] contact = |F| above this")
    ap.add_argument("--rows", type=int, default=150_000, help="contact rows clustered (the paper: 150k)")
    ap.add_argument("--lev", type=float, default=0.52)
    ap.add_argument("--knb", type=int, default=30)
    ap.add_argument("--n_sub", type=int, default=30_000)
    ap.add_argument("--pose_weight", type=float, default=0.0, help="the paper's pose weight (0: wrench only)")
    ap.add_argument("--mcs_frac", type=float, default=0.005, help="HDBSCAN min cluster size / n_sub (>= 30)")
    ap.add_argument("--min_samples", type=int, default=10, help="HDBSCAN min_samples")
    ap.add_argument("--method", default="eom", help="HDBSCAN cluster_selection_method (eom, leaf)")
    ap.add_argument("--runs", type=int, default=3, help="subsample runs (stability = their pairwise ARI)")
    ap.add_argument("--no_hand", action="store_true", help="skip the hand-wrench clustering (faster)")
    ap.add_argument("--thin_mm", type=float, default=0.1, help="dedupe grid [mm, and deg]; 0: off")
    ap.add_argument("--thin_dir", type=float, default=0.05, help="dedupe grid on the unit force direction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.sweeps, "modes")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(a.sweeps, a.glob)))
    X, cols, src = load(paths)
    c = {k: i for i, k in enumerate(cols)}
    P = X[:, c["x"]:c["x"] + 6].astype(np.float64)
    W = X[:, c["wx"]:c["wx"] + 6].astype(np.float64)
    HW = X[:, c["hwx"]:c["hwx"] + 6].astype(np.float64)
    F = np.linalg.norm(W[:, :3], axis=1)
    con = F > a.deadband
    print(f"{len(X)} rows from {len(paths)} files; contact (|F| > {a.deadband} N) {con.mean():.3f}", flush=True)
    rng = np.random.default_rng(a.seed)
    idx = np.flatnonzero(con)
    # Dwell: the peck search sits stuck for steps, seated plugs press for seconds, so many rows repeat one state.
    # The paper's sweeps move continuously; repeated states would form tiny dense blobs that HDBSCAN splits into
    # modes. Keep one row per cell of a grid on the pose (thin_mm, thin_mm per degree) and the wrench direction.
    if a.thin_mm > 0:
        u = W[idx, :3] / np.maximum(F[idx, None], 1e-9)
        q = np.c_[np.round(P[idx, :3] / a.thin_mm), np.round(P[idx, 3:] / a.thin_mm), np.round(u / a.thin_dir)]
        _, first = np.unique(q.astype(np.int64), axis=0, return_index=True)
        print(f"thinned {len(idx)} contact rows to {len(first)} distinct states", flush=True)
        idx = np.sort(idx[first])
    if len(idx) > a.rows:
        idx = np.sort(rng.choice(idx, a.rows, replace=False))
    Pc, Wc, HWc, srcc = P[idx], W[idx], HW[idx], src[idx]
    R = rotvec_to_R(Pc[:, 3:])
    tip = Pc[:, :3] - R[:, :, 2] * TIP_DEPTH
    tilt = np.rad2deg(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    reg = region(tip, X[idx, c["seated"]])
    f_sock = np.einsum("nij,nj->ni", R, Wc[:, :3])  # the force on the plug, socket frame

    D, rank, ell = descriptors(Pc, Wc, a.lev, a.knb)
    cpar = dict(runs=a.runs, mcs_frac=a.mcs_frac, min_samples=a.min_samples, method=a.method)
    lab, k, noise, k_runs, stab = cluster(mix_pose(D, Pc, a.lev, a.pose_weight), a.n_sub, a.seed, **cpar)
    print(f"contact wrench: k = {k} (runs {k_runs}), noise {noise:.2f}, stability ARI {np.round(stab, 3).tolist()}, "
          f"ell {ell * 1e3:.1f} mm; constraint-rank shares "
          f"{ {int(r): round(float((rank == r).mean()), 3) for r in np.unique(rank)} } ({time.time() - t0:.0f} s)",
          flush=True)

    # The robot's view: the hand wrench (hand frame, about the fingertip point) with the env's sensor model.
    nz = np.r_[[0.3] * 3, [0.005] * 3]
    HWm = HWc + rng.normal(size=HWc.shape) * nz + rng.uniform(-1, 1, size=HWc.shape) * nz
    from sklearn.metrics import adjusted_rand_score
    if a.no_hand:
        lab_h, k_h, k_runs_h, stab_h, ari_h, ell_h = np.zeros_like(lab), 1, [], [], float("nan"), float("nan")
    else:
        Dh, rank_h, ell_h = descriptors(Pc, HWm, a.lev, a.knb)
        lab_h, k_h, noise_h, k_runs_h, stab_h = cluster(mix_pose(Dh, Pc, a.lev, a.pose_weight), a.n_sub, a.seed, **cpar)
        ari_h = float(adjusted_rand_score(lab, lab_h))
    print(f"measured hand wrench: k = {k_h} (runs {k_runs_h}), stability {np.round(stab_h, 3).tolist()}; "
          f"ARI vs the contact-wrench modes {ari_h:.3f}", flush=True)

    names = [os.path.basename(p).rsplit(".", 1)[0] for p in paths]
    modes = []
    for m in range(k):
        s = lab == m
        fd = f_sock[s] / np.maximum(np.linalg.norm(f_sock[s], axis=1, keepdims=True), 1e-9)
        md = fd.mean(0)
        modes.append(dict(
            mode=f"c{m}", share=float(s.mean()), n=int(s.sum()), rank_mean=float(rank[s].mean()),
            rank_shares={int(r): round(float((rank[s] == r).mean()), 3) for r in np.unique(rank[s])},
            force_median_N=float(np.median(np.linalg.norm(Wc[s, :3], axis=1))),
            force_dir_socket=np.round(md / max(np.linalg.norm(md), 1e-9), 3).tolist(),
            force_dir_coherence=float(np.linalg.norm(md)),
            torque_dir_plug=np.round(np.mean(Wc[s, 3:] / np.maximum(np.linalg.norm(Wc[s, 3:], axis=1, keepdims=True), 1e-12), 0), 3).tolist(),
            seated_share=float((reg[s] == 0).mean()),
            tip_mean_mm=np.round(tip[s].mean(0), 2).tolist(), tip_sd_mm=np.round(tip[s].std(0), 2).tolist(),
            tip_r_median_mm=float(np.median(np.hypot(tip[s, 0], tip[s, 1] - PLUG_DY))),
            tilt_median_deg=float(np.median(tilt[s])),
            region={REGIONS[r]: round(float((reg[s] == r).mean()), 3) for r in range(4)},
            sources={names[i]: round(float((srcc[s] == i).mean()), 3) for i in range(len(names))},
            contacts_median=float(np.median(X[idx[s], c["ncon"]])),
            cable_touch=float((X[idx[s], c["cable_f"]] > 0.1).mean()),
            hand_mode_purity=float(np.bincount(lab_h[s]).max() / s.sum()),
        ))
    res = dict(files=names, rows=int(len(X)), contact_share=float(con.mean()), deadband=a.deadband,
               clustered=int(len(idx)), pose_weight=a.pose_weight, cluster_params=dict(cpar, n_sub=a.n_sub), ell_mm=ell * 1e3, k=k, k_runs=k_runs, noise=noise, stability_ari=stab,
               rank_shares={int(r): float((rank == r).mean()) for r in np.unique(rank)},
               hand=dict(k=k_h, k_runs=k_runs_h, stability_ari=stab_h, ari_vs_contact=ari_h, ell_mm=ell_h * 1e3),
               region_shares={REGIONS[r]: float((reg == r).mean()) for r in range(4)}, modes=modes,
               secs=time.time() - t0)
    json.dump(res, open(os.path.join(out, "modes.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "modes.npz"), idx=idx, labels=lab, labels_hand=lab_h, rank=rank,
                        descriptor=D.astype(np.float32), pose=Pc.astype(np.float32), wrench=Wc.astype(np.float32),
                        tip=tip.astype(np.float32), tilt=tilt.astype(np.float32), region=reg, src=srcc,
                        f_socket=f_sock.astype(np.float32), files=np.array(paths))
    for r in modes:
        print(f"  {r['mode']}: {r['share']:.1%}, rank {r['rank_mean']:.2f}, |F| {r['force_median_N']:.2f} N, "
              f"F dir {r['force_dir_socket']} ({r['force_dir_coherence']:.2f}), tau dir {r['torque_dir_plug']}, tip {r['tip_mean_mm']} "
              f"(r {r['tip_r_median_mm']:.1f}), tilt {r['tilt_median_deg']:.1f}, region {r['region']}", flush=True)
    figures(out, res, lab, mix_pose(D, Pc, a.lev, a.pose_weight), tip, f_sock, reg, a.seed)
    print(f"done ({time.time() - t0:.0f} s) -> {out}", flush=True)


def figures(out, res, lab, D, tip, f_sock, reg, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from sklearn.manifold import TSNE

    k = res["k"]
    cmap = plt.get_cmap("tab10" if k <= 10 else "tab20")
    col = [cmap(i % cmap.N) for i in range(k)]
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(lab), min(6000, len(lab)), replace=False)
    Y = TSNE(2, perplexity=30, init="pca", random_state=seed).fit_transform(D[sub])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for m in range(k):
        s = lab[sub] == m
        ax.scatter(Y[s, 0], Y[s, 1], s=3, color=col[m], label=f"c{m} ({res['modes'][m]['share']:.0%})")
        if s.any():
            ax.text(*np.median(Y[s], 0), f"c{m}", fontsize=9, weight="bold", ha="center")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"USB-A contact modes: t-SNE of the cone descriptor ({len(sub)} of {len(lab)} contact rows)")
    ax.legend(markerscale=4, fontsize=7, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "modes_tsne.png"), dpi=150)
    plt.close(fig)

    ncol = min(k, 5)
    nrow = 2 * int(np.ceil(k / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.9 * nrow), squeeze=False)
    for m in range(k):
        r0, cc = 2 * (m // ncol), m % ncol
        s = np.flatnonzero(lab == m)
        s = s if len(s) <= 1500 else rng.choice(s, 1500, replace=False)
        info = res["modes"][m]
        a1, a2 = axs[r0, cc], axs[r0 + 1, cc]
        a1.add_patch(Circle((0, 0), PLATE_R, fill=False, lw=0.8, color="0.5"))
        a1.add_patch(Rectangle((-PLUG_HALF[0], PLUG_DY - PLUG_HALF[1]), 2 * PLUG_HALF[0], 2 * PLUG_HALF[1], fill=False,
                               lw=0.8, color="0.2"))
        a1.scatter(tip[s, 0], tip[s, 1], s=2, color=col[m], alpha=0.5)
        fm = np.array(info["force_dir_socket"]) * info["force_dir_coherence"]
        cx, cy = np.median(tip[s, 0]), np.median(tip[s, 1])
        a1.annotate("", (cx + 6 * fm[0], cy + 6 * fm[1]), (cx, cy), arrowprops=dict(arrowstyle="->", lw=1.5))
        a1.set_xlim(-16, 16), a1.set_ylim(-16, 16), a1.set_aspect("equal")
        dom = max(info["region"], key=info["region"].get)
        a1.set_title(f"c{m}: {info['share']:.1%}, rank {info['rank_mean']:.1f}\n{dom} {info['region'][dom]:.0%}, "
                     f"|F| {info['force_median_N']:.1f} N", fontsize=8)
        a1.tick_params(labelsize=6)
        rr = np.hypot(tip[s, 0], tip[s, 1] - PLUG_DY)
        a2.axhline(FACE_Z, color="0.5", lw=0.6), a2.axhline(SHELL_TOP_Z, color="0.7", lw=0.6, ls="--")
        a2.axhline(PANEL_TOP_Z, color="0.5", lw=0.6, ls=":"), a2.axhline(-TIP_DEPTH, color="0.2", lw=0.6)
        a2.scatter(rr, tip[s, 2], s=2, color=col[m], alpha=0.5)
        a2.annotate("", (np.median(rr) + 4 * np.hypot(fm[0], fm[1]), np.median(tip[s, 2]) + 4 * fm[2]),
                    (np.median(rr), np.median(tip[s, 2])), arrowprops=dict(arrowstyle="->", lw=1.5))
        a2.set_xlim(0, 16), a2.set_ylim(-6, 9)
        a2.set_xlabel("tip offset r [mm]", fontsize=7), a2.set_ylabel("tip z [mm]", fontsize=7)
        a2.tick_params(labelsize=6)
    for m in range(k, (nrow // 2) * ncol):
        axs[2 * (m // ncol), m % ncol].axis("off"), axs[2 * (m // ncol) + 1, m % ncol].axis("off")
    fig.suptitle("USB-A contact modes (true socket frame): tip, top view (plate circle, plug footprint) and side view "
                 "(face, shell top, panel, pocket floor); arrow = mean force on the plug", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "modes_cards.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
