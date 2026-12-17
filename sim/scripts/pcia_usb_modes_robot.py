"""The robot's view of the contact modes (workstream "modes", task 3): can what the robot measures tell the modes of
scripts/pcia_usb_modes.py apart, and tell "on the face" from "in the shell" online?

What the robot has, per step (sweep columns): the hand's wrench (hw*, ht*: the arm spring's, hand frame, torque about
the fingertip point), the hand's pose (hand_*, from the arm's kinematics), the in-hand camera's plug pose (meas_*: the
true plug x the episode's constant bias D), and a socket estimate. The hand's wrench, moved to the plug:

    f_P = -R_hm^T f_H,    tau_P = -R_hm^T (tau_H - p_hm x f_H)     (quasi-static: the hand + cable + plug in balance)

with (R_hm, p_hm) the measured plug in the hand frame: the contact wrench on the plug, plug frame, about its origin
(checked: with the TRUE plug pose and no noise it matches the contact wrench, force cos 1.000, torque cos 0.999
median). The sensor model is the env's (CableEnvCfg.wrench_noise / wrench_bias): N(0, 0.3 N / 0.005 N m) per step,
plus a per-episode bias U(-0.3, 0.3) N / U(-0.005, 0.005) N m, both on the hand-frame wrench, before the transport.

A. Clustering (the paper's descriptor, neighbourhoods in the true pose, as pcia_usb_modes.py's hand check): the raw
   hand-frame wrench, the plug-frame wrench (true in-hand pose / measured, without and with noise, 1 step or a window
   mean); ARI against the contact-wrench modes.
B. Online classification, per row, robot-observable features only, split by episode: the plug-frame wrench (1 step or a
   `win`-step mean), the measured plug relative to a socket estimate (perfect / registered: 3 mm lateral, 0.3 mm
   height, 2.5 deg tilt medians / the env's prior ep_obs), the measured tip height since the episode's first detected
   contact (no estimate needed). Targets: the geometric region (on the face or panel = adverse, in the shell or seated
   = nominal), the modes' nominal/adverse class (mode_class.json), the modes themselves.

    ./run_usb.sh python scripts/pcia_usb_modes_robot.py --modes logs/pcia/modes_all --out logs/pcia/modes_robot_all
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cable_assembly_sim.pcia.modes import descriptors  # noqa: E402
from pcia_usb_modes import PLUG_DY, SHELL_TOP_Z, TIP_DEPTH, cluster, region, rotvec_to_R  # noqa: E402

NOISE = np.r_[[0.3] * 3, [0.005] * 3]
BIAS = np.r_[[0.3] * 3, [0.005] * 3]
REG_ERR = dict(lateral_mm=3.0, height_mm=0.3, tilt_deg=2.5, yaw_deg=2.0)
"""Medians of the registered socket's error (pcia_usb_report.md sec. 3: ~3 mm lateral, 0.2-0.4 mm height, 2.3 deg
tilt); yaw is not reported there: 2 deg assumed."""


def R_to_rotvec(R):
    """Rotation matrices -> rotation vectors [rad] (angles < pi)."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), -1)
    s = np.sin(th)
    k = np.where(s[:, None] > 1e-9, th[:, None] / (2 * np.maximum(s[:, None], 1e-12)), 0.5)
    return v * k


def transport(HW, RX, pX, Rm, pm):
    """The hand's wrench (hand frame, about the hand point) -> the contact wrench on the plug (plug frame, about its
    origin), from the plug pose (Rm, pm) and the hand's (RX, pX), positions in mm."""
    R_hm = np.einsum("nji,njk->nik", RX, Rm)
    p_hm = np.einsum("nji,nj->ni", RX, pm - pX) * 1e-3
    f, t = HW[:, :3], HW[:, 3:]
    return np.c_[-np.einsum("nji,nj->ni", R_hm, f), -np.einsum("nji,nj->ni", R_hm, t - np.cross(p_hm, f))]


def episode_draws(keys, rng, med):
    """A socket-estimate error per episode with the given medians: (R_e (k,3,3), p_e (k,3) mm)."""
    k = len(keys)
    lat = rng.normal(size=(k, 2)) * med["lateral_mm"] / 1.1774  # Rayleigh median = 1.1774 sigma
    hz = rng.normal(size=k) * med["height_mm"] / 0.6745
    tilt = rng.normal(size=(k, 2)) * med["tilt_deg"] / 1.1774
    yaw = rng.normal(size=k) * med["yaw_deg"] / 0.6745
    return rotvec_to_R(np.c_[tilt, yaw]), np.c_[lat, hz]


def pose_rel(Rm, pm, Re, pe):
    """The measured plug relative to a socket estimate: the tip [mm] and the rotation vector [deg], estimate frame."""
    Rr = np.einsum("nji,njk->nik", Re, Rm)
    pr = np.einsum("nji,nj->ni", Re, pm - pe)
    tip = pr - Rr[:, :, 2] * TIP_DEPTH
    return np.c_[tip, np.rad2deg(R_to_rotvec(Rr))]


def per_file(path, rows_sel, rows_nat, a, rng):
    """Robot-observable features for the selected rows of one sweep file (and their `win`-step history)."""
    d = np.load(path)
    X = d["rows"]
    cols = list(d["cols"])
    c = {k: i for i, k in enumerate(cols)}
    n = len(X)
    world, ep, t = (X[:, c[k]].astype(np.int64) for k in ("world", "ep", "t"))
    ekey = world * 100_000 + ep
    order = np.lexsort((t, ekey))
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    ek_sorted = ekey[order]
    # The sensor: per-step noise and a per-episode bias on the hand-frame wrench.
    ukeys, einv = np.unique(ekey, return_inverse=True)
    bias = (2 * rng.random((len(ukeys), 6)) - 1) * BIAS
    HW = X[:, c["hwx"]:c["hwx"] + 6].astype(np.float64)
    HWm = HW + rng.normal(size=HW.shape) * NOISE * a.noise_scale + bias[einv] * a.noise_scale
    # Contact as the robot detects it: |f| above thr for 2 consecutive steps; the episode's first such row.
    fl = np.linalg.norm(HWm[:, :3], axis=1) > a.contact_thr
    fs = fl[order]
    same_prev = np.r_[False, ek_sorted[1:] == ek_sorted[:-1]]
    det = fs & np.r_[False, fs[:-1]] & same_prev
    first_of = {}
    for j in np.flatnonzero(det)[::-1]:  # reversed: the earliest wins
        first_of[ek_sorted[j]] = order[j]
    first_row = np.array([first_of.get(k, -1) for k in ukeys])

    tgt = np.r_[rows_sel, rows_nat]
    W = a.win
    # The window: the target row and up to W - 1 earlier rows of the same episode.
    win = np.full((len(tgt), W), -1, np.int64)
    for j in range(W):
        p = pos[tgt] - j
        ok = p >= 0
        ok[ok] &= ek_sorted[p[ok]] == ekey[tgt[ok]]
        win[ok, j] = order[p[ok]]
    need = np.unique(np.r_[win[win >= 0], first_row[first_row >= 0]])
    g = lambda name, r: X[r, c[name]:c[name] + 6].astype(np.float64)  # noqa: E731
    Pn, Hn, Mn, Wn = g("x", need), g("hand_x", need), g("meas_x", need), g("wx", need)
    RX, RP, RM = rotvec_to_R(Hn[:, 3:]), rotvec_to_R(Pn[:, 3:]), rotvec_to_R(Mn[:, 3:])
    loc = {r: i for i, r in enumerate(need)}
    li = lambda rr: np.array([loc[r] for r in rr])  # noqa: E731
    T_true = transport(HW[need], RX, Hn[:, :3], RP, Pn[:, :3])  # clean, true in-hand pose
    T_meas = transport(HW[need], RX, Hn[:, :3], RM, Mn[:, :3])  # clean, measured in-hand pose
    T_rob = transport(HWm[need], RX, Hn[:, :3], RM, Mn[:, :3])  # the robot's: noisy, measured pose
    tipm_z = (Mn[:, :3] - RM[:, :, 2] * TIP_DEPTH)[:, 2]

    i0 = li(tgt)
    wl = np.where(win >= 0, win, tgt[:, None])
    wi = np.vectorize(loc.get)(wl)
    wm = (win >= 0)[..., None]
    mean_w = lambda A: (A[wi] * wm).sum(1) / wm.sum(1)  # noqa: E731
    out = dict(
        pose=Pn[i0], wrench=Wn[i0], hand_raw=HW[tgt], hand_meas=HWm[tgt], hand_meas_win=mean_w(HWm[need]),
        plug_true=T_true[i0], plug_meas=T_meas[i0], plug_rob=T_rob[i0], plug_rob_win=mean_w(T_rob),
        seated=X[tgt, c["seated"]], ekey=ekey[tgt], t=t[tgt], det=fl[tgt], tipm_z=tipm_z[i0],
    )
    # History: the measured tip's height against its height at the episode's first detected contact [mm].
    fr = first_row[np.searchsorted(ukeys, ekey[tgt])]
    has = (fr >= 0) & (t[tgt] >= np.where(fr >= 0, t[np.maximum(fr, 0)], 0))
    z_first = np.where(fr >= 0, tipm_z[li(np.where(fr >= 0, fr, need[0]))], np.nan)
    out["dz_first"] = np.where(has, out["tipm_z"] - z_first, np.nan)
    # Socket estimates: perfect, registered (synthetic, per episode), the env's prior (ep_obs, per episode).
    Rm, pm = RM[i0], Mn[i0, :3]
    I = np.broadcast_to(np.eye(3), (len(tgt), 3, 3))
    out["rel_perfect"] = pose_rel(Rm, pm, I, np.zeros((len(tgt), 3)))
    Re_k, pe_k = episode_draws(ukeys, rng, REG_ERR)
    j = np.searchsorted(ukeys, ekey[tgt])
    out["rel_reg"] = pose_rel(Rm, pm, Re_k[j], pe_k[j])
    okey = d["ep_world"].astype(np.int64) * 100_000 + d["ep_ep"].astype(np.int64)
    o = dict(zip(okey.tolist(), range(len(okey))))
    oj = np.array([o.get(k, 0) for k in ekey[tgt].tolist()])
    obs = d["ep_obs"].astype(np.float64)[oj]
    out["rel_prior"] = pose_rel(Rm, pm, rotvec_to_R(obs[:, 3:]), obs[:, :3])
    ns = len(rows_sel)
    return {k: v[:ns] for k, v in out.items()}, {k: v[ns:] for k, v in out.items()}, n


def feats(S, name, ell):
    """Feature sets for the classifiers."""
    def wr(A):
        F = np.linalg.norm(A[:, :3], axis=1, keepdims=True)
        return np.c_[A[:, :3] / np.maximum(F, 1e-9), F, A[:, 3:] / ell]
    parts = dict(
        hand=lambda: wr(S["hand_meas"]), hand_win=lambda: wr(S["hand_meas_win"]),
        wrench=lambda: wr(S["plug_rob"]), wrench_win=lambda: wr(S["plug_rob_win"]),
        wrench_true=lambda: wr(S["wrench"]),
        force_win=lambda: wr(S["plug_rob_win"])[:, :4],
        pose_perfect=lambda: S["rel_perfect"], pose_reg=lambda: S["rel_reg"], pose_prior=lambda: S["rel_prior"],
        hist=lambda: S["dz_first"][:, None],
    )
    return np.concatenate([parts[p]() for p in name.split("+")], 1)


FEATURE_SETS = ["hand", "hand_win", "wrench", "wrench_win", "force_win", "pose_prior", "pose_reg", "pose_perfect",
                "hist", "wrench_win+hist", "wrench_win+pose_prior", "wrench_win+pose_reg", "wrench_win+pose_reg+hist",
                "wrench_win+pose_perfect", "wrench_true+pose_perfect"]


def classify(S, y, groups, sets, ell, seed, multiclass=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(y, y, groups))
    res = {}
    for s in sets:
        Xf = feats(S, s, ell)
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed,
                                           class_weight="balanced").fit(Xf[tr], y[tr])
        p = m.predict(Xf[te])
        r = dict(acc=float(accuracy_score(y[te], p)), bal_acc=float(balanced_accuracy_score(y[te], p)))
        if not multiclass:
            pr = m.predict_proba(Xf[te])[:, 1]
            r.update(auc=float(roc_auc_score(y[te], pr)), recall_adverse=float((p[y[te] == 1] == 1).mean()),
                     recall_nominal=float((p[y[te] == 0] == 0).mean()))
        res[s] = r
        print(f"    {s:28s} acc {r['acc']:.3f} bal {r['bal_acc']:.3f}"
              + ("" if multiclass else f" AUC {r['auc']:.3f} rec adv {r['recall_adverse']:.3f} "
                 f"nom {r['recall_nominal']:.3f}"), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="logs/pcia/modes_all")
    ap.add_argument("--win", type=int, default=5, help="steps in the window mean (0.25 s at 20 Hz)")
    ap.add_argument("--contact_thr", type=float, default=1.5, help="[N] measured contact (2 steps)")
    ap.add_argument("--nat_frac", type=float, default=0.03, help="share of all contact rows in the natural sample")
    ap.add_argument("--no_cluster", action="store_true")
    ap.add_argument("--noise_scale", type=float, default=1.0, help="x the env's sensor noise and bias (sensitivity)")
    ap.add_argument("--sets", default=None, help="comma list of feature sets for the binary targets (default: all)")
    ap.add_argument("--no_modes_class", action="store_true", help="skip the multi-class mode classifier")
    ap.add_argument("--save_rows", action="store_true", help="save per-row robot features + labels (rows.npz)")
    ap.add_argument("--min_samples", type=int, default=10, help="HDBSCAN min_samples of the clustering part (A)")
    ap.add_argument("--mcs_frac", type=float, default=0.005, help="HDBSCAN min cluster size / n_sub (A)")
    ap.add_argument("--no_classify", action="store_true", help="part A only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/pcia/modes_robot_all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    z = np.load(os.path.join(a.modes, "modes.npz"))
    info = json.load(open(os.path.join(a.modes, "modes.json")))
    cpath = os.path.join(a.modes, "mode_class.json")
    if os.path.exists(cpath):
        adverse_mode = np.array([m["adverse"] for m in json.load(open(cpath))["modes"]])
    else:  # no geometric test: a mode is adverse when most of its rows are on the face or panel
        r_ = z["region"]
        adverse_mode = np.array([(r_[z["labels"] == m] >= 2).mean() > 0.5 for m in range(info["k"])])
        print(f"  no mode_class.json: adverse from the region majority: {adverse_mode.tolist()}", flush=True)
    files, idx, src, lab = [str(f) for f in z["files"]], z["idx"], z["src"], z["labels"]
    S_parts, N_parts, order_parts = [], [], []
    off = 0
    for i, f in enumerate(files):
        sel = np.flatnonzero(src == i)
        rows_sel = idx[sel] - off
        d = np.load(f)
        Wf = d["rows"][:, list(d["cols"]).index("wx"):list(d["cols"]).index("wx") + 3]
        con = np.flatnonzero(np.linalg.norm(Wf, axis=1) > info["deadband"])
        del d, Wf
        rows_nat = np.sort(rng.choice(con, int(a.nat_frac * len(con)), replace=False))
        S, Nn, n = per_file(f, rows_sel, rows_nat, a, rng)
        S["file"], Nn["file"] = np.full(len(rows_sel), i), np.full(len(rows_nat), i)
        S_parts.append(S), N_parts.append(Nn), order_parts.append(sel)
        off += n
        print(f"  {os.path.basename(f)}: {len(rows_sel)} clustered rows, {len(rows_nat)} natural ({time.time() - t0:.0f} s)",
              flush=True)
    sel_all = np.concatenate(order_parts)
    inv = np.empty(len(sel_all), np.int64)
    inv[sel_all] = np.arange(len(sel_all))
    S = {k: np.concatenate([p[k] for p in S_parts])[inv] for k in S_parts[0]}
    Nn = {k: np.concatenate([p[k] for p in N_parts]) for k in N_parts[0]}
    assert np.allclose(S["pose"], z["pose"], atol=1e-3), "row alignment"
    del S_parts, N_parts

    # Agreement of the robot's plug-frame wrench with the contact wrench, per row.
    def agree(A, B):
        cf = (A[:, :3] * B[:, :3]).sum(1) / np.maximum(np.linalg.norm(A[:, :3], axis=1) * np.linalg.norm(B[:, :3], axis=1), 1e-12)
        ct = (A[:, 3:] * B[:, 3:]).sum(1) / np.maximum(np.linalg.norm(A[:, 3:], axis=1) * np.linalg.norm(B[:, 3:], axis=1), 1e-12)
        return dict(force_cos_median=float(np.median(cf)), force_cos_p10=float(np.percentile(cf, 10)),
                    force_angle_median_deg=float(np.median(np.rad2deg(np.arccos(np.clip(cf, -1, 1))))),
                    torque_cos_median=float(np.median(ct)), torque_cos_p10=float(np.percentile(ct, 10)),
                    torque_err_median_Nm=float(np.median(np.linalg.norm(A[:, 3:] - B[:, 3:], axis=1))))
    W = S["wrench"]
    agreement = {k: agree(S[k], W) for k in ("plug_true", "plug_meas", "plug_rob", "plug_rob_win")}
    agreement["contact_torque_median_Nm"] = float(np.median(np.linalg.norm(W[:, 3:], axis=1)))
    agreement["measured_contact_share"] = float(S["det"].mean())
    for k, v in agreement.items():
        print(f"  agreement {k}: {v}", flush=True)

    if a.save_rows:
        keep = ("plug_rob", "plug_rob_win", "hand_meas_win", "rel_reg", "rel_prior", "rel_perfect", "dz_first", "det",
                "seated", "ekey", "t", "file", "wrench")
        np.savez_compressed(os.path.join(a.out, "rows.npz"), labels=lab, region=z["region"], pose=z["pose"],
                            adverse_mode=adverse_mode, ell=info["ell_mm"] * 1e-3,
                            **{("file_idx" if k == "file" else k): S[k].astype(np.float32) for k in keep})

    # A. Clustering the robot's wrench with the paper's descriptor (neighbourhoods in the true pose).
    clus = {}
    if not a.no_cluster:
        from sklearn.metrics import adjusted_rand_score as ari
        P = S["pose"]
        for k in ("hand_meas", "plug_true", "plug_meas", "plug_rob", "plug_rob_win", "wrench:force", "plug_rob:force",
                  "plug_rob_win:force"):
            if k.endswith(":force"):  # force direction only (torque dropped): unit force, its cone
                A = S[k.split(":")[0]].copy()
                A[:, 3:] = 0.0
                D, rank, ell = descriptors(P, A, 0.52, 30, ell=1.0)
            else:
                D, rank, ell = descriptors(P, S[k], 0.52, 30)
            l2, k2, noise, kr, stab = cluster(D, 30_000, a.seed, 3, a.mcs_frac, a.min_samples)
            clus[k] = dict(k=k2, k_runs=kr, stability=stab, ari_vs_contact=float(ari(lab, l2)), ell_mm=ell * 1e3)
            print(f"  cluster {k}: k {k2} (runs {kr}), stability {np.round(stab, 3).tolist()}, ARI vs contact modes "
                  f"{clus[k]['ari_vs_contact']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    # B. Online classification.
    if a.no_classify:
        res = dict(modes=a.modes, k=info["k"], noise=(NOISE * a.noise_scale).tolist(), agreement=agreement,
                   clustering=clus, cluster_params=dict(min_samples=a.min_samples, mcs_frac=a.mcs_frac),
                   secs=time.time() - t0)
        json.dump(res, open(os.path.join(a.out, "robot_cluster.json"), "w"), indent=1)
        print(f"done ({time.time() - t0:.0f} s) -> {a.out}/robot_cluster.json", flush=True)
        return
    ell = info["ell_mm"] * 1e-3
    groups = S["file"] * 10**8 + S["ekey"]
    y_region = (z["region"] >= 2).astype(int)  # face or panel: adverse
    y_mode_adv = adverse_mode[lab].astype(int)
    print(f"  targets: region adverse share {y_region.mean():.3f}; mode adverse share {y_mode_adv.mean():.3f}; "
          f"agreement region vs mode class {(y_region == y_mode_adv).mean():.3f}", flush=True)
    cl = {}
    sets = a.sets.split(",") if a.sets else FEATURE_SETS
    print("  [region: face/panel vs shell/seated; clustered rows]", flush=True)
    cl["region"] = classify(S, y_region, groups, sets, ell, a.seed)
    print("  [mode class (mode_class.json): adverse vs nominal; clustered rows]", flush=True)
    cl["mode_adverse"] = classify(S, y_mode_adv, groups, sets, ell, a.seed)
    if not a.no_modes_class:
        print(f"  [the {info['k']} modes; clustered rows]", flush=True)
        cl["modes"] = classify(S, lab, groups, ["wrench", "wrench_win", "wrench_win+pose_reg",
                                                "wrench_win+pose_reg+hist", "wrench_win+pose_perfect",
                                                "wrench_true+pose_perfect", "wrench_true"], ell, a.seed,
                               multiclass=True)
    # Natural distribution (every contact row equally, dwell included): the region target.
    R = rotvec_to_R(Nn["pose"][:, 3:])
    tipN = Nn["pose"][:, :3] - R[:, :, 2] * TIP_DEPTH
    regN = region(tipN, Nn["seated"])
    yN = (regN >= 2).astype(int)
    print(f"  [region; natural sample of {len(yN)} contact rows, adverse share {yN.mean():.3f}, regions "
          f"{np.bincount(regN, minlength=4) / len(regN)}]", flush=True)
    cl["region_natural"] = classify(Nn, yN, Nn["file"] * 10**8 + Nn["ekey"], sets, ell, a.seed)
    # Height alone: the registered estimate's tip height against the shell top (a threshold, no learning).
    zt = S["rel_reg"][:, 2]
    thr = dict()
    for th in (5.0, 5.3, 5.54, 5.8):
        p = (zt > th).astype(int)
        thr[str(th)] = dict(acc=float((p == y_region).mean()),
                            bal_acc=float(0.5 * ((p[y_region == 1] == 1).mean() + (p[y_region == 0] == 0).mean())))
    cl["height_threshold_reg"] = thr
    print(f"  height threshold on the registered estimate: {thr}", flush=True)

    res = dict(modes=a.modes, k=info["k"], win=a.win, contact_thr=a.contact_thr, reg_err=REG_ERR,
               noise=(NOISE * a.noise_scale).tolist(), bias=(BIAS * a.noise_scale).tolist(), agreement=agreement, clustering=clus, classify=cl,
               secs=time.time() - t0)
    json.dump(res, open(os.path.join(a.out, "robot.json"), "w"), indent=1)
    figure(a.out, res)
    print(f"done ({time.time() - t0:.0f} s) -> {a.out}", flush=True)


def figure(out, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cl = res["classify"]
    sets = [s for s in FEATURE_SETS if s in cl["region"] and s in cl["region_natural"]]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(sets))
    for j, (key, lbl, col) in enumerate((("region", "region (clustered rows)", "#4c72b0"),
                                          ("region_natural", "region (all contact rows)", "#8fb0d9"),
                                          ("mode_adverse", "mode class", "#dd8452"))):
        ax.barh(y + (j - 1) * 0.27, [cl[key][s]["bal_acc"] for s in sets], 0.27, color=col, label=lbl)
    ax.set_yticks(y), ax.set_yticklabels(sets, fontsize=8)
    ax.axvline(0.5, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(0.4, 1.0), ax.set_xlabel("balanced accuracy, held-out episodes")
    ax.set_title("Adverse (on the face / panel) vs nominal (in the shell / seated) from robot-observable features",
                 fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "robot_classify.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
