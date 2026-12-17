"""PARTIAL: its sections A-B ran (logs/pcia/cable_sensor/eval_AB.json); the rest not run (docs/pcia_cable_handoff.md item 5).

Pooled evaluation of the cable-as-force-sensor features (scripts/pcia_cable_sensor.py's per-file outputs).

A. Contact detection ROC: per-row detection at fixed false-alarm rates (thresholds on the pooled quiet-free rows),
   persistence 1 / 2 steps, |F| > 0.5 / 1 N, by EI third and by file; light contacts (ncon > 0, |F| <= 0.5) and
   release transients; camera OR wrench fusion.
B. Latency at every clean free -> contact onset: first firing after the touch, relative to |F| crossing 0.5 / 1 N; the
   true |F| at detection; paired against the wrench.
C. Force direction: a linear compliance map from the deflection (rv_xy, dP_xy) x EI to the contact wrench's lateral
   force and torque (plug frame), fitted on half the episodes; angle errors vs the robot's transported wrench.
D. Face vs shell (and which wall / which edge) from deflection features against the wrench (HistGradientBoosting,
   balanced, split by episode), as pcia_usb_modes_robot.py.

    ./run_usb.sh python scripts/pcia_cable_sensor_eval.py --parts ABCD
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcia_cable_sensor import EI_EDGES, FILES, OUT  # noqa: E402

FARS = (1e-2, 1e-3, 1e-4)
KEY = ["c0_bend", "c0_bend_m3", "c1_bend_m3", "c2_bend", "c2_bend_m3", "c3_bend_m3", "c2L2_bend_m3",
       "c0R1_bend", "c2R1_bend_m3", "c0_comb_m3", "c0_lat_m3", "c2_comb_m3", "c0_rate3", "c2_rate3",
       "hand_env", "hand_env_m3", "hand_env_tare_m3", "hand_hw", "hand_hw_m3", "hand_hw_tare_m3",
       "plug_env", "plug_env_m3", "plug_hw_m3"]
FUSE = [("c2_bend_m3", "hand_hw_tare_m3"), ("c0_bend", "hand_hw_tare_m3"), ("c2_bend_m3", "hand_env_m3"),
        ("c3_bend_m3", "hand_hw_tare_m3")]
LAB = {0: "quiet free", 1: "|F| > 0.5", 2: "release transient", 3: "light contact"}


def ei_third(EI):
    return np.clip(np.searchsorted(np.asarray(EI_EDGES[1:3]), EI), 0, 2)


def thr_at(neg, far):
    return float(np.quantile(neg.astype(np.float64), 1 - far))


def auc(neg, pos, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.choice(neg, min(n, len(neg)))
    b = rng.choice(pos, min(n, len(pos)))
    s = np.r_[a, b].astype(np.float64)
    r = s.argsort().argsort().astype(np.float64)
    return float((r[len(a):].sum() - len(b) * (len(b) - 1) / 2) / (len(a) * len(b)))


def load_rows(out, files):
    R = []
    for f in files:
        r = np.load(os.path.join(out, f"{f}_rows.npz"))
        R.append(dict(names=list(r["names"]), lab=r["lab"], F=r["Fmag"], EI=r["EI"], post=r["post"], reg=r["reg"],
                      S1=r["S1"], S2=r["S2"], n_all=r["n_all"], file=f))
    names = R[0]["names"]
    for r in R:
        assert r["names"] == names
    return R, names


def part_a(R, names, res):
    print("\n== A. per-row detection (thresholds at the pooled quiet-free rows' quantile) ==", flush=True)
    lab = np.concatenate([r["lab"] for r in R])
    F = np.concatenate([r["F"] for r in R])
    EI = np.concatenate([r["EI"] for r in R])
    fid = np.concatenate([np.full(len(r["lab"]), i) for i, r in enumerate(R)])
    th3 = ei_third(EI)
    out = {}
    thr_tab = {}
    for pk in ("S1", "S2"):
        S = np.concatenate([r[pk] for r in R]).astype(np.float32)
        for k in KEY:
            j = names.index(k)
            s = S[:, j]
            neg, pos5, pos1 = s[lab == 0], s[(lab == 1)], s[(lab == 1) & (F > 1)]
            row = dict(auc05=auc(neg, pos5))
            for far in FARS:
                th = thr_at(neg, far)
                d = dict(thr=th, tpr05=float((pos5 > th).mean()), tpr1=float((pos1 > th).mean()),
                         light=float((s[lab == 3] > th).mean()), release=float((s[lab == 2] > th).mean()))
                d["tpr05_EI"] = [float((s[(lab == 1) & (th3 == i)] > th).mean()) for i in range(3)]
                d["far_EI"] = [float((s[(lab == 0) & (th3 == i)] > th).mean()) for i in range(3)]
                d["tpr05_file"] = {R[i]["file"]: float((s[(lab == 1) & (fid == i)] > th).mean()) for i in range(len(R))}
                d["far_file"] = {R[i]["file"]: float((s[(lab == 0) & (fid == i)] > th).mean()) for i in range(len(R))}
                row[f"far{far:g}"] = d
                if pk == "S2":
                    thr_tab[(k, far)] = th
            out[f"{k}|{pk}"] = row
            if pk == "S2" or k in ("c0_bend", "c2_bend_m3", "hand_env", "hand_hw_m3"):
                d3 = row["far0.001"]
                print(f"  {k:18s} {pk} AUC {row['auc05']:.3f} | FAR 1e-3: thr {d3['thr']:6.2f} TPR(>0.5) {d3['tpr05']:.3f} "
                      f"(>1) {d3['tpr1']:.3f} EI soft/mid/stiff {'/'.join(f'{x:.2f}' for x in d3['tpr05_EI'])} "
                      f"light {d3['light']:.2f} release {d3['release']:.2f} | FAR 1e-2 TPR {row['far0.01']['tpr05']:.3f} "
                      f"1e-4 {row['far0.0001']['tpr05']:.3f}", flush=True)
    res["A_rows"] = out
    # fusion: camera OR wrench, the FAR budget split to maximise TPR (persistence 2)
    S = np.concatenate([r["S2"] for r in R]).astype(np.float32)
    fus = {}
    for ck, wk in FUSE:
        c, w = S[:, names.index(ck)], S[:, names.index(wk)]
        for far in (1e-2, 1e-3):
            best = None
            for share in np.linspace(0.0, 1.0, 11):
                tc = thr_at(c[lab == 0], far * share) if share > 0 else np.inf
                tw = thr_at(w[lab == 0], far * (1 - share)) if share < 1 else np.inf
                fire = (c > tc) | (w > tw)
                fa = float(fire[lab == 0].mean())
                tp = float(fire[lab == 1].mean())
                if fa <= far * 1.05 and (best is None or tp > best["tpr05"]):
                    best = dict(share_cam=float(share), thr_cam=float(tc), thr_wr=float(tw), far=fa, tpr05=tp,
                                tpr1=float(fire[(lab == 1) & (F > 1)].mean()),
                                tpr05_EI=[float(fire[(lab == 1) & (th3 == i)].mean()) for i in range(3)],
                                light=float(fire[lab == 3].mean()))
            fus[f"{ck}|{wk}|{far:g}"] = best
            print(f"  fusion {ck} OR {wk} FAR {far:g}: {best}", flush=True)
    res["A_fusion"] = fus
    # precision on the natural mix (rows of each label in their true proportion) at FAR 1e-3
    nat = np.sum([r["n_all"] for r in R], 0)
    prec = {}
    for k in ("c0_bend", "c2_bend_m3", "hand_env", "hand_env_m3", "hand_hw_m3", "plug_env"):
        th = thr_tab[(k, 1e-3)]
        s = S[:, names.index(k)]
        rate = [float((s[lab == i] > th).mean()) for i in range(4)]
        tp = rate[1] * nat[1] + rate[3] * nat[3]  # contact rows (light contact is contact)
        fp = rate[0] * nat[0] + rate[2] * nat[2]  # free rows (incl. release transients)
        prec[k] = dict(precision=float(tp / max(tp + fp, 1)), rates=rate, n_all=nat.tolist())
    res["A_precision"] = prec
    print("  precision of the contact flag (natural mix, FAR 1e-3, 2 steps):",
          {k: round(v["precision"], 4) for k, v in prec.items()}, flush=True)
    return thr_tab


def part_b(out_dir, files, names, thr_tab, res):
    print("\n== B. onsets: latency and force at detection (FAR 1e-3 thresholds, 2 steps) ==", flush=True)
    pre = 10
    allr = {}
    per_file = {}
    O = [np.load(os.path.join(out_dir, f"{f}_onsets.npz")) for f in files]
    dets = ["c0_bend", "c0_bend_m3", "c2_bend_m3", "c3_bend_m3", "c2L2_bend_m3", "c0R1_bend", "c2_comb_m3",
            "hand_env", "hand_env_m3", "hand_hw_m3", "hand_hw_tare_m3", "plug_env"]
    first = {}
    for fi, (f, o) in enumerate(zip(files, O)):
        F = o["Fmag"].astype(np.float64)
        S2 = o["S2"]
        Fz = np.nan_to_num(F[:, pre:], nan=0.0)
        t05 = np.where((Fz > 0.5).any(1), (Fz > 0.5).argmax(1), -1)
        t1 = np.where((Fz > 1.0).any(1), (Fz > 1.0).argmax(1), -1)
        for k in dets:
            j = names.index(k)
            th = thr_tab[(k, 1e-3)]
            s = np.nan_to_num(S2[:, :, j].astype(np.float32), nan=-1.0)
            already = (s[:, pre - 1] > th)  # firing the step before the touch (free air): not a detection
            post = s[:, pre:] > th
            tf = np.where(post.any(1), post.argmax(1), -1)
            Ff = np.where(tf >= 0, Fz[np.arange(len(tf)), np.maximum(tf, 0)], np.nan)
            first.setdefault(k, []).append(dict(tf=tf, t05=t05, t1=t1, already=already, Ff=Ff, EI=o["EI"],
                                                file=np.full(len(tf), fi), tilt=o["tilt"], amp=o["amp"],
                                                hlat=np.nanmean(o["hlat"][:, pre:pre + 6], 1),
                                                reg=o["reg"][:, pre + 2]))
    for k in dets:
        d = {kk: np.concatenate([x[kk] for x in first[k]]) for kk in first[k][0]}
        first[k] = d
    base = first["hand_env"]
    for k in dets:
        d = first[k]
        ok = (~d["already"]) & (d["t05"] >= 0)
        det = ok & (d["tf"] >= 0)
        lat = (d["tf"] - d["t05"])[det]
        th3 = ei_third(d["EI"])

        def summ(m):
            mm = ok & m
            dd = mm & (d["tf"] >= 0)
            la = (d["tf"] - d["t05"])[dd]
            return dict(n=int(mm.sum()), detected40=float(dd.sum() / max(mm.sum(), 1)),
                        within_2=float(((d["tf"] - d["t05"]) <= 2)[dd].sum() / max(mm.sum(), 1)),
                        within_5=float(((d["tf"] - d["t05"]) <= 5)[dd].sum() / max(mm.sum(), 1)),
                        lat_p50=float(np.median(la)) if len(la) else None,
                        lat_p90=float(np.percentile(la, 90)) if len(la) else None,
                        F_at_det_p50=float(np.nanmedian(d["Ff"][dd])) if dd.any() else None,
                        F_at_det_p90=float(np.nanpercentile(d["Ff"][dd], 90)) if dd.any() else None)
        r = dict(all=summ(np.ones(len(ok), bool)), already=float(d["already"].mean()),
                 EI=[summ(th3 == i) for i in range(3)], file={files[i]: summ(d["file"] == i) for i in range(len(files))})
        # paired vs the env / hw wrench: share of onsets this detector fires strictly earlier / later
        for bk in ("hand_env", "hand_hw_m3"):
            b = first[bk]
            both = ok & (~b["already"]) & (d["tf"] >= 0) & (b["tf"] >= 0)
            r[f"vs_{bk}"] = dict(n=int(both.sum()), earlier=float((d["tf"] < b["tf"])[both].mean()),
                                 later=float((d["tf"] > b["tf"])[both].mean()),
                                 only_this=float((ok & (d["tf"] >= 0) & (b["tf"] < 0)).sum() / max(ok.sum(), 1)),
                                 only_other=float((ok & (d["tf"] < 0) & (b["tf"] >= 0)).sum() / max(ok.sum(), 1)))
        allr[k] = r
        a_ = r["all"]
        print(f"  {k:16s} n {a_['n']} det40 {a_['detected40']:.3f} <=2 {a_['within_2']:.3f} <=5 {a_['within_5']:.3f} "
              f"lat p50/p90 {a_['lat_p50']}/{a_['lat_p90']} |F| at det p50/p90 {a_['F_at_det_p50']:.2f}/"
              f"{a_['F_at_det_p90']:.2f} already-on {r['already']:.3f} | EI det40 "
              f"{'/'.join(f'{x['detected40']:.2f}' for x in r['EI'])} | vs hw: earlier {r['vs_hand_hw_m3']['earlier']:.2f} "
              f"only-this {r['vs_hand_hw_m3']['only_this']:.2f} only-hw {r['vs_hand_hw_m3']['only_other']:.2f}",
              flush=True)
        for fn, v in r["file"].items():
            print(f"      {fn:20s} n {v['n']} det40 {v['detected40']:.3f} <=5 {v['within_5']:.3f} lat p50 {v['lat_p50']} "
                  f"|F| p50 {v['F_at_det_p50']}", flush=True)
    # what makes the camera miss a touch: tilt at the touch, lateral hand speed, region
    d = first["c2_bend_m3"]
    ok = (~d["already"]) & (d["t05"] >= 0)
    miss = ok & ((d["tf"] < 0) | (d["tf"] - d["t05"] > 5))
    drivers = {}
    for nm, v, edges in (("tilt_deg", d["tilt"], [0, 1, 2, 3, 5, 8, 90]), ("hand_lat_mm_step", d["hlat"], [0, 0.05, 0.1, 0.2, 0.4, 1, 10])):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = ok & (v >= lo) & (v < hi)
            if m.sum() > 30:
                rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), det_within5=float(1 - miss[m].mean())))
        drivers[nm] = rows
        print(f"  c2_bend_m3 detected within 5 steps vs {nm}: " + ", ".join(
            f"[{x['lo']},{x['hi']}) {x['det_within5']:.2f} (n {x['n']})" for x in rows), flush=True)
    res["B_onsets"] = allr
    res["B_drivers"] = drivers
    return first


def wr_feats(A, ell=0.01):
    F = np.linalg.norm(A[:, :3], axis=1, keepdims=True)
    return np.c_[A[:, :3] / np.maximum(F, 1e-9), F, A[:, 3:] / ell]


def ang2(a, b):
    """Angle between 2-vectors [deg]."""
    c = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def load_contact(out_dir, files):
    C = []
    for i, f in enumerate(files):
        z = np.load(os.path.join(out_dir, f"{f}_contact.npz"))
        d = {k: z[k] for k in z.files}
        d["grp"] = d["ekey"] + i * 10 ** 12
        d["file"] = np.full(len(d["ekey"]), i)
        C.append(d)
    keys = set(C[0])
    for d in C[1:]:
        keys &= set(d)
    return {k: np.concatenate([d[k] for d in C]) for k in keys}


def part_c(C, res, seed=0):
    print("\n== C. force direction from the deflection ==", flush=True)
    rng = np.random.default_rng(seed)
    g = np.unique(C["grp"])
    tr_g = set(rng.choice(g, len(g) // 2, replace=False).tolist())
    tr = np.array([x in tr_g for x in C["grp"].tolist()])
    EI = C["EI"].astype(np.float64)
    Y = np.c_[C["Fp"][:, :2], C["Tq"][:, :2]].astype(np.float64)  # lateral force, torque about x, y (plug frame)
    out = {}
    for cam in ("c0", "c2"):
        for win in ("", "_m5"):
            Xd = np.c_[C[f"rv_{cam}{win}"][:, :2], C[f"dP_{cam}{win}"][:, :2]].astype(np.float64)
            Xs = Xd * EI[:, None] * 1e3  # scale: EI in 1e-3 N m^2
            A, *_ = np.linalg.lstsq(Xs[tr], Y[tr], rcond=None)
            P = Xs @ A
            te = ~tr
            r2 = [float(1 - ((Y[te, j] - P[te, j]) ** 2).mean() / Y[te, j].var()) for j in range(4)]
            # with the population's median EI (no stiffness estimate): direction unchanged, magnitude off by EI/med
            Pm = (Xd * np.median(EI) * 1e3) @ A
            Flat = np.linalg.norm(Y[:, :2], axis=1)
            rows = []
            for lo, hi in ((0.005, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 10)):
                m = te & (Flat >= lo) & (Flat < hi)
                if m.sum() < 50:
                    continue
                e = ang2(P[m, :2], Y[m, :2])
                ratio = np.linalg.norm(P[m, :2], axis=1) / Flat[m]
                ratio_m = np.linalg.norm(Pm[m, :2], axis=1) / Flat[m]
                row = dict(lo=lo, hi=hi, n=int(m.sum()), ang_p50=float(np.median(e)), ang_p90=float(np.percentile(e, 90)),
                           within30=float((e < 30).mean()), mag_ratio_p50=float(np.median(ratio)),
                           mag_ratio_iqr=[float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
                           mag_ratio_medEI_iqr=[float(np.percentile(ratio_m, 25)), float(np.percentile(ratio_m, 75))])
                for wk in ("wr_env", "wr_env_m5", "wr_hw_m5", "wr_clean"):
                    if wk in C:
                        ew = ang2(C[wk][m, :2].astype(np.float64), Y[m, :2])
                        row[f"{wk}_ang_p50"] = float(np.median(ew))
                        row[f"{wk}_within30"] = float((ew < 30).mean())
                rows.append(row)
            T = np.linalg.norm(Y[:, 2:], axis=1)
            mt = te & (T > 0.005)
            et = ang2(P[mt, 2:], Y[mt, 2:])
            ewt = {wk: float(np.median(ang2(C[wk][mt, 3:5].astype(np.float64), Y[mt, 2:]))) for wk in
                   ("wr_env_m5", "wr_hw_m5", "wr_clean") if wk in C}
            out[f"{cam}{win}"] = dict(A=A.tolist(), r2=r2, lateral=rows, torque_ang_p50=float(np.median(et)),
                                      torque_within30=float((et < 30).mean()), torque_n=int(mt.sum()),
                                      wrench_torque_ang_p50=ewt)
            print(f"  camera {cam}{win}: R2 Fx {r2[0]:.3f} Fy {r2[1]:.3f} Tx {r2[2]:.3f} Ty {r2[3]:.3f}; torque angle p50 "
                  f"{np.median(et):.1f} deg (wrench env/hw/clean {ewt})", flush=True)
            for row in rows:
                print(f"     |F_lat| [{row['lo']},{row['hi']}) n {row['n']}: angle p50 {row['ang_p50']:.1f} p90 "
                      f"{row['ang_p90']:.1f} <30deg {row['within30']:.2f}; |F| ratio p50 {row['mag_ratio_p50']:.2f} IQR "
                      f"{row['mag_ratio_iqr'][0]:.2f}-{row['mag_ratio_iqr'][1]:.2f} (median EI: "
                      f"{row['mag_ratio_medEI_iqr'][0]:.2f}-{row['mag_ratio_medEI_iqr'][1]:.2f}) | wrench angle p50 env "
                      f"{row.get('wr_env_ang_p50', np.nan):.1f} env5 {row.get('wr_env_m5_ang_p50', np.nan):.1f} hw5 "
                      f"{row.get('wr_hw_m5_ang_p50', np.nan):.1f} clean {row.get('wr_clean_ang_p50', np.nan):.1f}", flush=True)
    # 3D force direction: wrench alone vs camera lateral + wrench axial (fusion)
    A = np.array(out["c2_m5"]["A"])
    Xd = np.c_[C["rv_c2_m5"][:, :2], C["dP_c2_m5"][:, :2]].astype(np.float64)
    P = (Xd * EI[:, None] * 1e3) @ A
    te = ~tr
    Ft = C["Fp"].astype(np.float64)
    m = te & (np.linalg.norm(Ft, axis=1) > 0.5)
    three = {}
    for wk in ("wr_env_m5", "wr_hw_m5"):
        W = C[wk][:, :3].astype(np.float64)
        fused = np.c_[P[:, :2], W[:, 2]]

        def ang3(a, b):
            c = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
            return np.rad2deg(np.arccos(np.clip(c, -1, 1)))
        ew, ef = ang3(W[m], Ft[m]), ang3(fused[m], Ft[m])
        ez = ang3(np.c_[P[m, :2], np.maximum(W[m, 2], 0.5)], Ft[m])
        three[wk] = dict(wrench_p50=float(np.median(ew)), wrench_p90=float(np.percentile(ew, 90)),
                         fused_p50=float(np.median(ef)), fused_p90=float(np.percentile(ef, 90)),
                         fused_clampz_p50=float(np.median(ez)), n=int(m.sum()))
        print(f"  3D force direction (|F| > 0.5), {wk}: wrench p50/p90 {np.median(ew):.1f}/{np.percentile(ew, 90):.1f} deg; "
              f"camera lateral + wrench axial {np.median(ef):.1f}/{np.percentile(ef, 90):.1f}", flush=True)
    res["C_force"] = out
    res["C_force3d"] = three
    # online stiffness: per episode, EI from the hw / env wrench's lateral force against the deflection (least squares)
    est = {}
    for wk in ("wr_env_m5", "wr_hw_m5", "wr_clean"):
        Wl = C[wk][:, :2].astype(np.float64)
        Pu = Xd @ A * 1e3  # prediction per unit EI
        num = np.zeros(len(g))
        den = np.zeros(len(g))
        gi = np.searchsorted(g, C["grp"])
        np.add.at(num, gi, (Pu[:, :2] * Wl).sum(1))
        np.add.at(den, gi, (Pu[:, :2] ** 2).sum(1))
        EIh = num / np.maximum(den, 1e-30)
        EIt = np.zeros(len(g))
        EIt[gi] = EI
        cnt = np.bincount(gi, minlength=len(g))
        ok = (cnt > 20) & (den > 0)
        lr = np.log10(np.maximum(EIh[ok], 1e-6) / EIt[ok])
        est[wk] = dict(n=int(ok.sum()), corr_log=float(np.corrcoef(np.log10(np.maximum(EIh[ok], 1e-6)),
                                                                   np.log10(EIt[ok]))[0, 1]),
                       abs_log_err_p50=float(np.median(np.abs(lr))), within_x2=float((np.abs(lr) < np.log10(2)).mean()))
        print(f"  per-episode EI from {wk} vs deflection: corr(log) {est[wk]['corr_log']:.2f}, |log10 err| p50 "
              f"{est[wk]['abs_log_err_p50']:.2f}, within x2 {est[wk]['within_x2']:.2f} (n {est[wk]['n']})", flush=True)
    res["C_stiffness"] = est
    return A


def part_d(C, A, res, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    print("\n== D. face vs shell, which wall, which edge ==", flush=True)
    Fm = np.linalg.norm(C["Fp"], axis=1)
    m = Fm > 0.75
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(m)
    if len(idx) > 300_000:
        idx = np.sort(rng.choice(idx, 300_000, replace=False))
    reg = C["reg"][idx]
    y = (reg >= 2).astype(int)  # face / panel = adverse
    grp = C["grp"][idx]
    EI = C["EI"][idx].astype(np.float64)

    def defl(cam):
        rv, dP = C[f"rv_{cam}"][idx], C[f"dP_{cam}"][idx]
        rv5, dP5 = C[f"rv_{cam}_m5"][idx], C[f"dP_{cam}_m5"][idx]
        b = np.linalg.norm(rv5[:, :2], axis=1)
        return np.c_[rv[:, :2], dP[:, :2], rv5[:, :2], dP5[:, :2], b, np.linalg.norm(dP5[:, :2], axis=1)]

    fs = {
        "defl_c0": lambda: defl("c0"),
        "defl_c2": lambda: defl("c2"),
        "defl_c2+kin": lambda: np.c_[defl("c2"), C["ddP5_c2"][idx][:, :2], C["dhand5"][idx]],
        "wr_env_m5": lambda: wr_feats(C["wr_env_m5"][idx].astype(np.float64)),
        "wr_hw_m5": lambda: wr_feats(C["wr_hw_m5"][idx].astype(np.float64)),
        "hist_wr_c2": lambda: C["dz_wr_c2"][idx][:, None],
        "hist_defl_c2": lambda: C["dz_defl_c2"][idx][:, None],
        "defl_c2+wr_env_m5": lambda: np.c_[defl("c2"), wr_feats(C["wr_env_m5"][idx].astype(np.float64))],
        "defl_c2+hist_defl_c2": lambda: np.c_[defl("c2"), C["dz_defl_c2"][idx]],
        "wr_env_m5+hist_wr_c2": lambda: np.c_[wr_feats(C["wr_env_m5"][idx].astype(np.float64)), C["dz_wr_c2"][idx]],
        "wr_hw_m5+hist_defl_c2": lambda: np.c_[wr_feats(C["wr_hw_m5"][idx].astype(np.float64)), C["dz_defl_c2"][idx]],
        "defl_c2+wr_hw_m5+hist_defl_c2": lambda: np.c_[defl("c2"), wr_feats(C["wr_hw_m5"][idx].astype(np.float64)),
                                                       C["dz_defl_c2"][idx]],
    }
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(y, y, grp))
    out = {}
    print(f"  {len(idx)} contact rows (|F| > 0.75), adverse share {y.mean():.3f}", flush=True)
    for nm, fn in fs.items():
        Xf = fn()
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed,
                                             class_weight="balanced").fit(Xf[tr], y[tr])
        p = clf.predict(Xf[te])
        pr = clf.predict_proba(Xf[te])[:, 1]
        out[nm] = dict(bal_acc=float(balanced_accuracy_score(y[te], p)), auc=float(roc_auc_score(y[te], pr)),
                       rec_face=float((p[y[te] == 1] == 1).mean()), rec_shell=float((p[y[te] == 0] == 0).mean()))
        print(f"    {nm:32s} bal {out[nm]['bal_acc']:.3f} AUC {out[nm]['auc']:.3f} face {out[nm]['rec_face']:.3f} "
              f"shell {out[nm]['rec_shell']:.3f}", flush=True)
    res["D_face_shell"] = out
    # which wall (in the shell, lateral force > 0.1 N): dominant axis + sign of the lateral force
    Ff = C["Fp"][idx].astype(np.float64)
    shell = (reg <= 1) & (np.linalg.norm(Ff[:, :2], axis=1) > 0.1)
    lab_true = np.where(np.abs(Ff[:, 0]) > np.abs(Ff[:, 1]), np.sign(Ff[:, 0]) * 1, np.sign(Ff[:, 1]) * 2)
    Xd = np.c_[C["rv_c2_m5"][idx][:, :2], C["dP_c2_m5"][idx][:, :2]].astype(np.float64)
    P = (Xd * EI[:, None] * 1e3) @ A
    walls = {}
    for nm, V in (("camera_c2_m5", P[:, :2]), ("wr_env_m5", C["wr_env_m5"][idx][:, :2]), ("wr_hw_m5", C["wr_hw_m5"][idx][:, :2])):
        V = V.astype(np.float64)
        lp = np.where(np.abs(V[:, 0]) > np.abs(V[:, 1]), np.sign(V[:, 0]) * 1, np.sign(V[:, 1]) * 2)
        walls[nm] = dict(n=int(shell.sum()), acc4=float((lp == lab_true)[shell].mean()))
    print(f"  which wall (in the shell, |F_lat| > 0.1 N, 4-way: dominant lateral axis and sign): " +
          ", ".join(f"{k} {v['acc4']:.3f}" for k, v in walls.items()) + f" (n {shell.sum()})", flush=True)
    # which edge on the face: sign of the torque about plug x and y (rows with |tau| > 0.005 N m on that axis)
    T = C["Tq"][idx].astype(np.float64)
    face = reg >= 2
    edges = {}
    for nm, V in (("camera_c2_m5", P[:, 2:]), ("wr_env_m5", C["wr_env_m5"][idx][:, 3:5]), ("wr_hw_m5", C["wr_hw_m5"][idx][:, 3:5])):
        V = V.astype(np.float64)
        accs = []
        for j in range(2):
            mm = face & (np.abs(T[:, j]) > 0.005)
            accs.append(float((np.sign(V[mm, j]) == np.sign(T[mm, j])).mean()))
        edges[nm] = accs
    print(f"  face edge torque sign (tau_x, tau_y; |tau| > 0.005 N m): " + ", ".join(
        f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in edges.items()), flush=True)
    res["D_walls"] = walls
    res["D_edges"] = edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--files", default=",".join(FILES))
    ap.add_argument("--parts", default="ABCD")
    ap.add_argument("--tag", default="eval")
    a = ap.parse_args()
    files = a.files.split(",")
    res = dict(files=files)
    thr_tab = None
    if "A" in a.parts or "B" in a.parts:
        R, names = load_rows(a.out, files)
        thr_tab = part_a(R, names, res)
        del R
    if "B" in a.parts:
        part_b(a.out, files, names, thr_tab, res)
    if "C" in a.parts or "D" in a.parts:
        C = load_contact(a.out, files)
        A = part_c(C, res)
        if "D" in a.parts:
            part_d(C, A, res)
    json.dump(res, open(os.path.join(a.out, f"{a.tag}.json"), "w"), indent=1, default=float)
    print(f"-> {os.path.join(a.out, a.tag + '.json')}")


if __name__ == "__main__":
    main()
