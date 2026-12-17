"""PARTIAL: ran on all five sweeps (2026-12-16); tasks 3-4 of the workstream not done (docs/pcia_cable_handoff.md item 5).

The cable as the force sensor (workstream "cable-sensor", ideas.md idea 3): per sweep file, the in-hand camera's
deflection signal against the hand wrench, for contact detection, force direction and face vs shell.

The deflection: the camera's plug pose in the HAND frame, T_hm = T_X^-1 T_m (hand pose from kinematics, meas = true
plug x the episode's constant bias D), relative to a free-hanging reference T_ref (robot-observable):
    rotation   rv = R_ref^T rotvec(R_hm R_ref^T)    (left difference: D cancels exactly; expressed in the plug frame)
    tip        dP = R_ref^T (tip_hm - tip_ref)       (the measured tip point, TIP_Z on the plug axis; D leaves
                                                     |dR| |p_D| ~ 0.05 mm median)
Only the BENDING part is used for detection: rv_xy (rotation about axes across the plug) and dP_xy (the tip's lateral
displacement). The twist (rv_z) and the axial part (dP_z) carry the slip model's roll / along-cable creep (up to 12 deg
and 5 mm in free air in the scripted sweep): not contact.
References: R1 = the mean over the episode's first K_REF steps (free air: the episodes start ~10-40 mm above the face);
R3 = R1, re-zeroed after every lift-off: once the plug has been free for RELEASE_GUARD steps, the mean over the next
K_REF steps becomes the reference (the protocol "re-zero in the air before the next touch"; its timing here comes from
the truth's ncon, standing in for the robot knowing it lifted clear). Contacts leave persistent offsets (slip in the
grasp, 1-8 deg) that R1 reads as contact forever. (An R2 = EMA while the detector is quiet was tried and dropped: the
offsets sit above any useful gate.)

Statistics (per row, larger = contact): `bend` |rv_xy| [deg], `lat` |dP_xy| [mm], `comb` sqrt(bend^2 + lat^2);
`*_m3` = norm of the 3-step causal mean of the components; `rate3` = comb of the change over 3 steps. Camera configs: CAMS (per-frame noise sigma per axis on the
measured plug: position [mm], rotation [deg]; lag = the deflection delayed by L steps, i.e. time-stamped images with
the hand pose taken at capture time).
Wrench statistics: |f| of the hand wrench (hand frame, arm spring = what the iiwa reports) with N(0, s) per step and a
per-episode bias U(-b, b) per axis: env (0.3 N) and hw (2 N); `_tare` subtracts the mean measured force over the first
K_REF steps; `plug_*` uses the TRUE plug contact force + noise (what register/ActiveTapper's flags use today).

Outputs (per file, --out): <tag>_rows.npz (negatives / positives subsample of every statistic, for pooled ROC),
<tag>_onsets.npz (statistic windows around every clean free->contact onset, for latency), <tag>_contact.npz
(contact-row features for force direction and face vs shell), <tag>_summary.json.

    ./run_usb.sh python scripts/pcia_cable_sensor.py --files scripted_s0_b0
    ./run_usb.sh python scripts/pcia_cable_sensor_eval.py        # pooled tables / figures
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

SWEEPS = "logs/pcia/usb_sweeps"
OUT = "logs/pcia/cable_sensor"
FILES = ["scripted_s0_b0", "scripted_s3_b0", "scripted_half_s1_b0", "tap_s4_b0", "policy_s2_b0"]
TIP = np.array([0.0, 0.0, -4.837])  # the plug tip on its axis, plug frame [mm] (pcia/active.py TIP_Z)
PLUG_DY, FACE_Z, SHELL_TOP_Z = 0.456, 6.2, 5.54  # pcia_usb_modes.py
K_REF = 5  # free-air reference window at the episode start [steps]
RELEASE_GUARD = 5  # negatives: no contact in the current and the previous 4 steps (else a release transient)
CAMS = {  # name: (sigma position mm, sigma rotation deg, lag steps)
    "c0": (0.0, 0.0, 0),
    "c1": (0.1, 0.2, 0),
    "c2": (0.2, 0.35, 0),
    "c3": (0.3, 0.5, 0),
    "c2L2": (0.2, 0.35, 2),
}
R1_CAMS = ("c0", "c2")  # statistics against R1 too (all cameras get R3)
WRENCH = {"env": (0.3, 0.3), "hw": (2.0, 2.0)}  # per-step sigma, per-episode bias half-range, per axis [N]
DET_DEFL = ("c2", "comb_m3", 1.2)  # provisional deflection detector for the history feature (stat, thr, 2 steps)
DET_WR = 1.5  # the modes' wrench detector (env noise, 2 steps)
EI_EDGES = (3e-4, 3e-4 * 10 ** (1 / 3), 3e-4 * 10 ** (2 / 3), 3.01e-3)  # geometric thirds


def load(path):
    """The sweep sorted by (episode, t), with per-row episode parameters and the padded (E, T) row index."""
    d = np.load(path)
    cols = [str(c) for c in d["cols"]]
    C = {c: i for i, c in enumerate(cols)}
    X = d["rows"]
    world, ep, t = (X[:, C[k]].astype(np.int64) for k in ("world", "ep", "t"))
    ek = world * 100_000 + ep
    order = np.lexsort((t, ek))
    X = X[order]
    ek, t = ek[order], t[order]
    u, start, cnt = np.unique(ek, return_index=True, return_counts=True)
    eid = np.repeat(np.arange(len(u)), cnt)
    okey = d["ep_world"].astype(np.int64) * 100_000 + d["ep_ep"].astype(np.int64)
    pos = dict(zip(okey.tolist(), range(len(okey))))
    oj = np.array([pos[k] for k in u.tolist()])
    ep_par = {k: d[f"ep_{k}"][oj] for k in ("EI", "pad_mu", "D", "amp")}
    T = int(t.max())
    P = np.full((len(u), T), -1, np.int64)
    P[eid, t - 1] = np.arange(len(X))
    gaps = int((cnt != (t[start + cnt - 1] - t[start] + 1)).sum())
    return dict(X=X, C=C, ek=ek, t=t, u=u, start=start, cnt=cnt, eid=eid, P=P, ep=ep_par, gaps=gaps)


def col(D, *names):
    return np.stack([D["X"][:, D["C"][n]] for n in names], 1).astype(np.float64)


def prev_row(D, k=1):
    """Row index k steps earlier in the same episode (itself at the start)."""
    r = np.arange(len(D["t"]))
    p = r - k
    first = D["start"][D["eid"]]
    return np.where(p >= first, p, first)


def causal_mean(D, A, m):
    """Mean of A (N, d) over the current and up to m - 1 earlier rows of the same episode."""
    S = A.copy()
    for k in range(1, m):
        S += A[prev_row(D, k)]
    return S / m  # at the episode start the first row repeats: a slight under-weighting, harmless


def persist(D, s, k):
    """min over the last k steps (the detector fires only after k consecutive rows above threshold)."""
    out = s.copy()
    for j in range(1, k):
        out = np.minimum(out, s[prev_row(D, j)])
    return out


def deflection(D, cam, rng):
    """(rv (N, 3) [deg], dP (N, 3) [mm], tip z of the measured plug in the socket frame [mm]) against R1."""
    sp, sr, lag = cam
    n = len(D["t"])
    qX = Rot.from_rotvec(np.deg2rad(col(D, "hand_a", "hand_b", "hand_c")))
    pX = col(D, "hand_x", "hand_y", "hand_z")
    qm = Rot.from_rotvec(np.deg2rad(col(D, "meas_a", "meas_b", "meas_c")))
    pm = col(D, "meas_x", "meas_y", "meas_z")
    if sr > 0:
        qm = qm * Rot.from_rotvec(np.deg2rad(rng.normal(size=(n, 3)) * sr))
    if sp > 0:
        pm = pm + rng.normal(size=(n, 3)) * sp
    tipz = (pm + qm.apply(TIP))[:, 2]
    Rhm = qX.inv() * qm
    tip = qX.inv().apply(pm - pX) + Rhm.apply(TIP)
    del qX, qm, pm, pX
    s, c = D["start"], D["cnt"]
    # R1: the rotation mean (about the first row) and the tip mean over the first K_REF rows
    first = s
    acc = np.zeros((len(s), 3))
    tacc = np.zeros((len(s), 3))
    kk = np.minimum(c, K_REF)
    for k in range(K_REF):
        r = s + np.minimum(k, c - 1)
        acc += (Rhm[first].inv() * Rhm[r]).as_rotvec()
        tacc += tip[r]
    Rref = Rhm[first] * Rot.from_rotvec(acc / K_REF)
    tref = tacc / K_REF
    del kk
    Rr = Rref[D["eid"]]
    rv = np.rad2deg(Rr.inv().apply((Rhm * Rr.inv()).as_rotvec()))
    dP = Rr.inv().apply(tip - tref[D["eid"]])
    if lag > 0:
        pr = prev_row(D, lag)
        rv, dP, tipz = rv[pr], dP[pr], tipz[pr]
    return rv.astype(np.float32), dP.astype(np.float32), tipz.astype(np.float32)


def comb_stats(D, rv, dP):
    """bend, lat, comb and their 3-step-mean versions."""
    V = np.c_[rv[:, :2], dP[:, :2]].astype(np.float64)
    out = {}
    for suf, A in (("", V), ("_m3", causal_mean(D, V, 3))):
        b = np.linalg.norm(A[:, :2], axis=1)
        l_ = np.linalg.norm(A[:, 2:], axis=1)
        out["bend" + suf], out["lat" + suf], out["comb" + suf] = b, l_, np.hypot(b, l_)
    V3 = V - V[prev_row(D, 3)]  # the change over 3 steps: blind to slow drift and to offsets in the reference
    out["rate3"] = np.hypot(np.linalg.norm(V3[:, :2], axis=1), np.linalg.norm(V3[:, 2:], axis=1))
    return {k: v.astype(np.float32) for k, v in out.items()}


def rezero(D, rv, dP, ncon):
    """R3: rv, dP with the bending components (rv_xy, dP_xy) re-referenced after every lift-off (small-angle: the
    offset subtracted in R1's frame). The offset = the mean over the K_REF steps after RELEASE_GUARD free steps that
    follow a contact; it applies from the next step on."""
    P = D["P"]
    E, T = P.shape
    ok = P >= 0
    V = np.c_[rv[:, :2], dP[:, :2]].astype(np.float64)
    Vp = np.zeros((E, T, 4))
    Vp[ok] = V[P[ok]]
    nc = np.zeros((E, T), bool)
    nc[ok] = ncon[P[ok]] > 0
    off = np.zeros((E, 4))
    offp = np.zeros((E, T, 4))
    run = np.zeros(E, np.int64)
    had = np.zeros(E, bool)
    need = RELEASE_GUARD + K_REF
    for t in range(T):
        offp[:, t] = off
        run = np.where(nc[:, t] | ~ok[:, t], 0, run + 1)
        had |= nc[:, t]
        upd = had & (run == need) & (t >= need)
        if upd.any():
            m = Vp[upd, t - K_REF + 1:t + 1].mean(1)
            off[upd] = m
    O = np.zeros((len(V), 4))
    O[P[ok]] = offp[ok]
    rv3, dP3 = rv.copy(), dP.copy()
    rv3[:, :2] -= O[:, :2].astype(np.float32)
    dP3[:, :2] -= O[:, 2:].astype(np.float32)
    return rv3, dP3


def wrench_stats(D, rng):
    """|f| of the measured hand force (env / hw noise; raw and tared) and of the true plug force + noise."""
    n = len(D["t"])
    E = len(D["u"])
    HF = col(D, "hwx", "hwy", "hwz")
    PF = col(D, "wx", "wy", "wz")
    out, keep = {}, {}
    for nm, (sig, b) in WRENCH.items():
        for src, F in (("hand", HF), ("plug", PF)):
            bias = (2 * rng.random((E, 3)) - 1) * b
            M = F + rng.normal(size=(n, 3)) * sig + bias[D["eid"]]
            if src == "hand":
                keep[nm] = M
            vs = [("", M)]
            if src == "hand":
                tare = np.zeros((E, 3))
                for k in range(K_REF):
                    tare += M[D["start"] + np.minimum(k, D["cnt"] - 1)]
                vs.append(("_tare", M - (tare / K_REF)[D["eid"]]))
            for suf, A in vs:
                out[f"{src}_{nm}{suf}"] = np.linalg.norm(A, axis=1).astype(np.float32)
                out[f"{src}_{nm}{suf}_m3"] = np.linalg.norm(causal_mean(D, A, 3), axis=1).astype(np.float32)
    return out, keep


def transport(HW, RX, pX, Rm, pm):
    """The hand's wrench (hand frame, about the hand point) -> the plug (plug frame, about its origin); mm positions.
    (pcia_usb_modes_robot.transport)"""
    R_hm = np.einsum("nji,njk->nik", RX, Rm)
    p_hm = np.einsum("nji,nj->ni", RX, pm - pX) * 1e-3
    f, t = HW[:, :3], HW[:, 3:]
    return np.c_[-np.einsum("nji,nj->ni", R_hm, f), -np.einsum("nji,nj->ni", R_hm, t - np.cross(p_hm, f))]


def region(tip, seated):
    """0 seated, 1 in the opening, 2 face, 3 panel (pcia_usb_modes.region)."""
    r = np.hypot(tip[:, 0], tip[:, 1] - PLUG_DY)
    reg = np.full(len(tip), 1)
    reg[tip[:, 2] > SHELL_TOP_Z] = 2
    reg[(tip[:, 2] < FACE_Z - 1.2) & (r > 10.5)] = 3
    reg[seated > 0.5] = 0
    return reg


def first_fire(D, fire):
    """Row index of the episode's first firing row (-1: none), per row's episode."""
    E = len(D["u"])
    fr = np.full(E, -1, np.int64)
    idx = np.flatnonzero(fire)[::-1]
    fr[D["eid"][idx]] = idx  # reversed: the earliest wins
    return fr


def onsets(D, ncon, Fmag, free_before=5, pre=10, post=40):
    """Clean free -> contact transitions: the first ncon > 0 step after >= free_before steps with ncon == 0 (and
    t > K_REF). Returns (rows of the touch (n,), window row index (n, pre + post + 1) with -1 outside the episode)."""
    P = D["P"]
    E, T = P.shape
    nc = np.zeros((E, T), bool)
    ok = P >= 0
    nc[ok] = ncon[P[ok]] > 0
    fr = np.zeros((E, T), bool)
    fr[ok] = ~nc[ok]
    run = np.zeros((E, T), np.int64)  # free steps immediately before t
    for t in range(1, T):
        run[:, t] = np.where(fr[:, t - 1], run[:, t - 1] + 1, 0)
    on = nc & (run >= free_before) & ok
    on[:, :K_REF + 1] = False
    e, t = np.nonzero(on)
    W = np.arange(-pre, post + 1)
    tt = t[:, None] + W[None, :]
    inb = (tt >= 0) & (tt < T)
    win = np.full(tt.shape, -1, np.int64)
    win[inb] = P[np.broadcast_to(e[:, None], tt.shape)[inb], tt[inb]]
    return P[e, t], win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default=SWEEPS)
    ap.add_argument("--files", default=",".join(FILES))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n_neg", type=int, default=120_000)
    ap.add_argument("--n_pos", type=int, default=120_000)
    ap.add_argument("--n_con", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for fi, tag in enumerate(a.files.split(",")):
        t0 = time.time()
        rng = np.random.default_rng(a.seed + 101 * fi)
        D = load(os.path.join(a.sweeps, tag + ".npz"))
        n = len(D["t"])
        print(f"[{tag}] {n} rows, {len(D['u'])} episodes, T {D['P'].shape[1]}, episodes with t gaps {D['gaps']} "
              f"({time.time() - t0:.0f} s)", flush=True)
        ncon = col(D, "ncon")[:, 0]
        cabf = col(D, "cable_f")[:, 0]
        Fp = col(D, "wx", "wy", "wz")
        Tq = col(D, "tx", "ty", "tz")
        Fmag = np.linalg.norm(Fp, axis=1)
        EI = D["ep"]["EI"][D["eid"]]
        S = {}
        defl = {}
        for cn, cam in CAMS.items():
            rv, dP, tipz = deflection(D, cam, rng)
            if cn in R1_CAMS:
                for k, v in comb_stats(D, rv, dP).items():
                    S[f"{cn}R1_{k}"] = v
            rv, dP = rezero(D, rv, dP, ncon)
            for k, v in comb_stats(D, rv, dP).items():
                S[f"{cn}_{k}"] = v
            if cn in ("c0", "c2"):
                defl[cn] = (rv, dP, tipz)
            print(f"  camera {cn} done ({time.time() - t0:.0f} s)", flush=True)
        W, HWm = wrench_stats(D, rng)
        S.update(W)
        names = sorted(S)
        # ---- negatives / positives (pooled ROC) ----
        t = D["t"]
        quiet = (ncon == 0) & (cabf == 0)
        recent = np.zeros(n, bool)  # a contact in the last RELEASE_GUARD - 1 steps (release transient)
        for k in range(1, RELEASE_GUARD):
            pr = prev_row(D, k)
            recent |= (ncon[pr] > 0) & (pr != np.arange(n))
        neg = np.flatnonzero(quiet & ~recent & (t > K_REF))
        rel = np.flatnonzero(quiet & recent)
        pos = np.flatnonzero(Fmag > 0.5)
        light = np.flatnonzero((ncon > 0) & (Fmag <= 0.5))
        cs = np.cumsum(ncon > 0)
        base = np.r_[0, cs][D["start"]][D["eid"]]
        anyc = (cs - (ncon > 0)) > base  # any contact earlier in the episode
        pick = lambda ix, m: np.sort(rng.choice(ix, min(m, len(ix)), replace=False)) if len(ix) else ix  # noqa: E731
        parts = [pick(neg, a.n_neg), pick(pos, a.n_pos), pick(rel, a.n_neg // 3), pick(light, a.n_neg // 3)]
        sel = np.concatenate(parts)
        lab = np.concatenate([np.full(len(p_), i, np.int8) for i, p_ in enumerate(parts)])
        S2 = {k: persist(D, S[k], 2) for k in names}
        tipT = col(D, "x", "y", "z")
        qT = Rot.from_rotvec(np.deg2rad(col(D, "a", "b", "c")))
        tip_true = tipT + qT.apply(TIP)
        tilt = np.rad2deg(np.linalg.norm(qT.as_rotvec()[:, :2], axis=1))
        del qT
        seated = col(D, "seated")[:, 0]
        reg_all = region(tip_true, seated)
        np.savez(os.path.join(a.out, f"{tag}_rows.npz"), names=np.array(names), lab=lab, Fmag=Fmag[sel].astype(np.float32),
                 EI=EI[sel].astype(np.float32), post=anyc[sel], reg=reg_all[sel].astype(np.int8),
                 n_all=np.array([len(neg), len(pos), len(rel), len(light)]),
                 S1=np.stack([S[k][sel] for k in names], 1).astype(np.float16),
                 S2=np.stack([S2[k][sel] for k in names], 1).astype(np.float16))
        # ---- onsets (latency) ----
        on_rows, win = onsets(D, ncon, Fmag)
        wv = win >= 0
        wi = np.where(wv, win, 0)
        # the hand's lateral speed across the plug axis [mm/step] (kinematics; plug axis from the camera)
        hx = col(D, "hand_x", "hand_y", "hand_z")
        vh = hx - hx[prev_row(D, 1)]
        zax = Rot.from_rotvec(np.deg2rad(col(D, "meas_a", "meas_b", "meas_c")[on_rows])).as_matrix()[:, :, 2]
        vw = vh[wi]
        hlat_w = np.linalg.norm(vw - (vw * zax[:, None, :]).sum(-1, keepdims=True) * zax[:, None, :], axis=-1)
        hlat_w[~wv] = np.nan
        np.savez(os.path.join(a.out, f"{tag}_onsets.npz"), names=np.array(names), valid=wv,
                 Fmag=np.where(wv, Fmag[wi], np.nan).astype(np.float32),
                 ncon=np.where(wv, ncon[wi], -1).astype(np.int16),
                 EI=EI[on_rows].astype(np.float32), post=anyc[on_rows], tilt=tilt[on_rows].astype(np.float32),
                 reg=np.where(wv, reg_all[wi], -1).astype(np.int8), hlat=hlat_w.astype(np.float32),
                 amp=D["ep"]["amp"][D["eid"][on_rows]].astype(np.float32),
                 S2=np.stack([np.where(wv, S2[k][wi], np.nan).astype(np.float16) for k in names], -1),
                 S1=np.stack([np.where(wv, S[k][wi], np.nan).astype(np.float16) for k in names], -1))
        print(f"  {len(neg)} negatives, {len(pos)} positives (|F| > 0.5), {len(on_rows)} onsets "
              f"({time.time() - t0:.0f} s)", flush=True)
        # ---- contact rows: force direction, face vs shell ----
        cand = np.flatnonzero((ncon > 0) & (Fmag > 0.05))
        cs_ = np.sort(rng.choice(cand, min(a.n_con, len(cand)), replace=False))
        RX = Rot.from_rotvec(np.deg2rad(col(D, "hand_a", "hand_b", "hand_c")[cs_])).as_matrix()
        pX = col(D, "hand_x", "hand_y", "hand_z")[cs_]
        Rm = Rot.from_rotvec(np.deg2rad(col(D, "meas_a", "meas_b", "meas_c")[cs_])).as_matrix()
        pm = col(D, "meas_x", "meas_y", "meas_z")[cs_]
        HT = col(D, "htx", "hty", "htz")
        sig_t = {"env": 0.005, "hw": 0.05}
        robot = {}
        for nm, M in HWm.items():
            # torque noise and bias of the same model (force part reused from wrench_stats)
            Tm = HT + rng.normal(size=HT.shape) * sig_t[nm] + ((2 * rng.random((len(D["u"]), 3)) - 1) * sig_t[nm])[D["eid"]]
            H6 = np.c_[M, Tm]
            robot[f"wr_{nm}"] = transport(H6[cs_], RX, pX, Rm, pm).astype(np.float32)
            robot[f"wr_{nm}_m5"] = transport(causal_mean(D, H6, 5)[cs_], RX, pX, Rm, pm).astype(np.float32)
            del Tm, H6
        robot["wr_clean"] = transport(np.c_[col(D, "hwx", "hwy", "hwz"), HT][cs_], RX, pX, Rm, pm).astype(np.float32)
        reg = reg_all[cs_]
        hist = {}
        # history: the measured tip's drop since the episode's first detected contact (wrench / deflection detector)
        firing = {"wr": persist(D, W["hand_env"], 2) > DET_WR,
                  "defl": S2[f"{DET_DEFL[0]}_{DET_DEFL[1]}"] > DET_DEFL[2]}
        for cn in ("c0", "c2"):
            tipz = defl[cn][2]
            for dn, fire in firing.items():
                fr = first_fire(D, fire)[D["eid"][cs_]]
                has = (fr >= 0) & (cs_ >= fr)
                hist[f"dz_{dn}_{cn}"] = np.where(has, tipz[cs_] - tipz[np.maximum(fr, 0)], np.nan).astype(np.float32)
        feats = {}
        for cn in ("c0", "c2"):
            rv, dP, _ = defl[cn]
            feats[f"rv_{cn}"] = rv[cs_]
            feats[f"dP_{cn}"] = dP[cs_]
            feats[f"rv_{cn}_m5"] = causal_mean(D, rv.astype(np.float64), 5)[cs_].astype(np.float32)
            feats[f"dP_{cn}_m5"] = causal_mean(D, dP.astype(np.float64), 5)[cs_].astype(np.float32)
            # the deflection's change over 5 steps against the hand's lateral motion (pinned vs sliding)
            p5 = prev_row(D, 5)
            feats[f"ddP5_{cn}"] = (dP - dP[p5])[cs_].astype(np.float32)
        hx = col(D, "hand_x", "hand_y", "hand_z")
        feats["dhand5"] = (hx - hx[prev_row(D, 5)])[cs_].astype(np.float32)
        np.savez(os.path.join(a.out, f"{tag}_contact.npz"), Fp=Fp[cs_].astype(np.float32), Tq=Tq[cs_].astype(np.float32),
                 EI=EI[cs_].astype(np.float32), reg=reg, ekey=D["ek"][cs_], t=D["t"][cs_], seated=seated[cs_],
                 tip_true=tip_true[cs_].astype(np.float32), ncon=ncon[cs_].astype(np.int16),
                 pad_mu=D["ep"]["pad_mu"][D["eid"][cs_]].astype(np.float32), **feats, **robot, **hist)
        # ---- quick per-file summary ----
        summ = dict(tag=tag, rows=n, episodes=len(D["u"]), negatives=int(len(neg)), positives=int(len(pos)),
                    onsets=int(len(on_rows)), post_contact_negatives=int(anyc[neg].sum()), release_rows=int(len(rel)), light_rows=int(len(light)), quick={})
        negm = S2  # per-row FAR 1e-3 threshold and TPR at |F| > 0.5 / 1, persistence 2
        for k in names:
            th = float(np.quantile(negm[k][neg], 1 - 1e-3)) if len(neg) else float("nan")
            summ["quick"][k] = dict(thr=th, tpr05=float((negm[k][pos] > th).mean()),
                                    tpr1=float((negm[k][Fmag > 1] > th).mean()))
        json.dump(summ, open(os.path.join(a.out, f"{tag}_summary.json"), "w"), indent=1)
        print(f"  quick (FAR 1e-3, 2 steps): " + ", ".join(
            f"{k} {v['thr']:.2f} -> {v['tpr05']:.2f}/{v['tpr1']:.2f}" for k, v in summ["quick"].items()
            if k.split("_")[0] in ("c0", "c2", "c0R1", "hand", "plug") and k.split("_")[-1] in ("bend", "m3", "rate3", "env", "hw")),
            flush=True)
        print(f"[{tag}] done ({time.time() - t0:.0f} s)", flush=True)
        del D, S, S2, W, HWm, defl, robot, feats


if __name__ == "__main__":
    main()
