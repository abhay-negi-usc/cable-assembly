"""D2's failures over time, from the policy contact sweep (scripts/pcia_usb_sweeps.py --mode policy): where failing
episodes end and spend their time, when they stall, tilt, force, what the commanded target does, against the
successes; and what a robot-observable stall detector would see (workstream "d2-stalls", docs/pcia_notes/d2_stalls.md).

No simulation: reads logs/pcia/usb_sweeps/policy_s2_b0.npz (D2 model_1400, 2048 worlds x 40 s, full pose error) and
the mode labels of logs/pcia/modes_all/modes.npz (src 0 = that sweep).

    ./run_usb.sh python scripts/pcia_usb_stall_analysis.py densify     # -> logs/pcia/d2_stalls/series.npz
    ./run_usb.sh python scripts/pcia_usb_stall_analysis.py analyse     # -> logs/pcia/d2_stalls/analysis.json, figs

Per episode the first episode of each world (ep 0, as the baseline evaluation: one episode per world, frozen at its
first end). Frames: "true" = the true socket (the sweep's frame); "est" = the env's socket estimate (what the robot
believes; the actions are framed in it). Robot-observable signals only use: the in-hand camera's (biased) plug pose
relative to the estimate, the hand's wrench with the env's sensor noise (0.3 N per step, 0.3 N per-episode bias),
the hand's pose, time.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

SWEEP = "logs/pcia/usb_sweeps/policy_s2_b0.npz"
MODES = "logs/pcia/modes_all"
OUT = "logs/pcia/d2_stalls"
TIP_DEPTH = 4.837  # mm, the tip below the plug origin
FACE_Z, SHELL_TOP_Z = 6.2, 5.54  # mm, socket frame (newton_usb.model)
STEP_DT = 0.05


def rot(rv_deg):
    return Rotation.from_rotvec(np.deg2rad(rv_deg.reshape(-1, 3))).as_matrix().reshape(*rv_deg.shape[:-1], 3, 3)


def densify(a):
    z = np.load(a.sweep)
    cols = [str(c) for c in z["cols"]]
    ci = {c: i for i, c in enumerate(cols)}
    R = z["rows"]
    ep = R[:, ci["ep"]].astype(int)
    m = ep == 0
    w = R[m, ci["world"]].astype(int)
    t = R[m, ci["t"]].astype(int) - 1  # 0..798
    X = R[m]
    del R
    n, T = int(w.max()) + 1, int(t.max()) + 1
    S = {}

    def put(name, v):
        arr = np.full((n, T) + v.shape[1:], np.nan, np.float32)
        arr[w, t] = v
        S[name] = arr

    c = lambda k: X[:, ci[k]]  # noqa: E731
    p = np.stack((c("x"), c("y"), c("z")), -1)
    Rt = rot(np.stack((c("a"), c("b"), c("c")), -1))
    tip = p - Rt[..., :, 2] * TIP_DEPTH
    tilt = np.degrees(np.arccos(np.clip(Rt[..., 2, 2], -1, 1)))
    put("p", p)
    put("tip", tip)
    put("tilt", tilt)
    # The contact wrench on the plug (plug frame) -> true socket frame.
    F = np.einsum("nij,nj->ni", Rt, np.stack((c("wx"), c("wy"), c("wz")), -1))
    put("F", F)
    # The hand's spring wrench (hand frame) -> true socket frame and estimate frame.
    Rh = rot(np.stack((c("hand_a"), c("hand_b"), c("hand_c")), -1))
    hw = np.stack((c("hwx"), c("hwy"), c("hwz")), -1)
    ht = np.stack((c("htx"), c("hty"), c("htz")), -1)
    put("hw_hand", hw)
    put("ht_hand", ht)
    Ro = rot(np.stack((c("est_a"), c("est_b"), c("est_c")), -1))
    po = np.stack((c("est_x"), c("est_y"), c("est_z")), -1)
    put("R_hand_est", np.einsum("nji,njk->nik", Ro, Rh))  # the hand in the estimate frame (robot-known)
    put("hw_est", np.einsum("nji,nj->ni", Ro, np.einsum("nij,nj->ni", Rh, hw)))
    put("hw_true", np.einsum("nij,nj->ni", Rh, hw))
    put("hand_est", np.einsum("nji,nj->ni", Ro, np.stack((c("hand_x"), c("hand_y"), c("hand_z")), -1) - po))
    # The measured plug (in-hand camera, biased) in the estimate frame.
    Rm = rot(np.stack((c("meas_a"), c("meas_b"), c("meas_c")), -1))
    pm = np.stack((c("meas_x"), c("meas_y"), c("meas_z")), -1)
    pm_e = np.einsum("nji,nj->ni", Ro, pm - po)
    Rm_e = np.einsum("nji,njk->nik", Ro, Rm)
    put("pm_est", pm_e)
    put("tipm_est", pm_e - Rm_e[..., :, 2] * TIP_DEPTH)
    put("axm_est", Rm_e[..., :, 2])  # the measured plug axis in the estimate frame
    put("ax_true", Rt[..., :, 2])
    for k in ("phase", "seated", "engaged", "ncon", "cable_f"):
        put(k, c(k))
    # Episode table (ep 0 of each world).
    E = {k[3:]: z[k] for k in z.files if k.startswith("ep_")}
    e0 = E["ep"] == 0
    order = np.argsort(E["world"][e0])
    ep_tab = {k: v[e0][order] for k, v in E.items()}
    # Did ep 0 end early (slip failure or voided)? Then the world has an ep 1.
    early = np.zeros(n, bool)
    early[np.unique(E["world"][E["ep"] > 0])] = True
    # Mode labels (subsample) on ep 0 rows.
    mz = np.load(os.path.join(a.modes, "modes.npz"), allow_pickle=True)
    sel = mz["src"] == 0
    idx, lab = mz["idx"][sel], mz["labels"][sel]
    rows_ep0 = np.flatnonzero(m)
    pos = np.searchsorted(rows_ep0, idx)
    ok = (pos < len(rows_ep0)) & (rows_ep0[np.clip(pos, 0, len(rows_ep0) - 1)] == idx)
    mode = np.full((n, T), -2, np.int8)  # -2 no label
    mode[w[pos[ok]], t[pos[ok]]] = lab[ok]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "series.npz")
    np.savez(path, early=early, mode=mode, **S, **{f"ep_{k}": v for k, v in ep_tab.items()})
    print(f"{n} worlds x {T} steps, {early.mean():.3f} ended early, {ok.sum()} mode labels -> {path}")


def groups_of(S):
    """End-state groups of each world's ep 0 (see the notes): seated, face_probing (the search still running),
    face_done (the search ended on the face), inside (in the opening, not seated), off_plate (on the panel), early
    (ended early: slip failure or voided)."""
    tilt, tip, ph, seated, early = S["tilt"], S["tip"], S["phase"], S["seated"], S["early"]
    n, T = tilt.shape
    valid = ~np.isnan(tilt)
    last = np.where(valid.any(1), T - 1 - np.argmax(valid[:, ::-1], 1), -1)
    w = np.arange(n)
    tl = tip[w, last]
    inside = (np.abs(tl[:, 0]) < 6.6) & (np.abs(tl[:, 1] - 0.456) < 3.0)
    g = np.full(n, "off_plate", object)
    g[inside] = "inside"
    face = tl[:, 2] > SHELL_TOP_Z
    g[face & (ph[w, last] != 3)] = "face_probing"
    g[face & (ph[w, last] == 3)] = "face_done"
    g[(seated[w, last] > 0.5) & ~early] = "seated"
    g[early] = "early"
    return g, last, valid


def q(x, qs=(10, 25, 50, 75, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [round(float(v), 2) for v in np.percentile(x, qs)] if len(x) else None


def probe_segments(ph, push, last, g, dt):
    """Probes (runs of search phase 0) after their first touch (push > 1 N): (group, dwell [s], end kind, later seated)."""
    out = []
    for i in range(len(g)):
        p, L = ph[i], last[i] + 1
        k = 0
        while k < L:
            if p[k] != 0:
                k += 1
                continue
            j = k
            while j < L and p[j] == 0:
                j += 1
            tt = np.flatnonzero(push[i, k:j] > 1.0)
            if len(tt):
                kind = "ongoing" if j >= L else ("sunk" if p[j] == 3 else "stuck")
                out.append((g[i], (j - k - tt[0]) * dt, kind))
            k = j
    return out


def detectors(ph, push_m, zt, last, wp, w, dz=0.3, d_seat=9.0, dt=STEP_DT):
    """First firing step of D1 (probe stall) and D2 (post-search stall) per world, without intervening, on robot
    signals (pcia_usb_stall.StallRecovery's logic)."""
    n = len(last)
    f1, f2, on2 = np.full(n, -1), np.full(n, -1), np.full(n, -1)
    kp, kw = int(round(wp / dt)), int(round(w / dt))
    for i in range(n):
        p, z, pu = ph[i], zt[i], push_m[i]
        t0, zhi, rec, hist = -1, -np.inf, -np.inf, []
        for t in range(last[i] + 1):
            if t > 0 and pu[t] > 1.0 and pu[t - 1] > 1.0:
                zhi = max(zhi, z[t])
            if p[t] == 0 and pu[t] > 1.0 and t0 < 0:
                t0 = t
            if p[t] != 0:
                t0 = -1
            if t0 >= 0 and t - t0 >= kp and f1[i] < 0:
                f1[i] = t
            if np.isfinite(zhi):
                rec = max(rec, zhi - z[t])
            hist.append(rec)
            if p[t] == 3:
                if on2[i] < 0:
                    on2[i] = t
                if (len(hist) > kw and rec < d_seat and hist[-1] - hist[-1 - kw] < dz and f2[i] < 0
                        and t - on2[i] >= kw):
                    f2[i] = t
    return f1, f2, on2


def analyse(a):

    S = np.load(os.path.join(a.out, "series.npz"))
    S = {k: S[k] for k in ("tilt", "tip", "phase", "seated", "early", "hw_est", "tipm_est", "F", "ep_obs")}
    if a.fig_only:
        g, last, valid = groups_of(S)
        return figure(S, g, valid, os.path.join(a.out, "regions_over_time.png"))
    g, last, valid = groups_of(S)
    n, T = S["tilt"].shape
    dt = STEP_DT
    w = np.arange(n)
    ph, tip, tilt = S["phase"], S["tip"], S["tilt"]
    push = -S["hw_est"][..., 2]
    rng = np.random.default_rng(0)
    push_m = push + rng.normal(0, 0.3, (n, T)) + rng.uniform(-0.3, 0.3, (n, 1))  # the env's sensor model
    zt = S["tipm_est"][..., 2]
    names = ["seated", "face_probing", "face_done", "off_plate", "inside", "early"]
    res = {"n": n, "groups": {k: round(float((g == k).mean()), 4) for k in names}}
    # Depth below the highest measured contact height, at the end.
    con = np.concatenate([np.zeros((n, 1), bool), (push_m[:, 1:] > 1.0) & (push_m[:, :-1] > 1.0)], 1) & valid
    zhi = np.where(con, zt, -np.inf).max(1)
    depth_end = zhi - zt[w, last]
    t_search_done = np.where((ph == 3).any(1), np.argmax(ph == 3, 1) * dt, np.nan)
    t_seat = np.where((S["seated"] > 0.5).any(1), np.argmax(S["seated"] > 0.5, 1) * dt, np.nan)
    hmag = np.linalg.norm(S["hw_est"], axis=-1)
    per = {}
    for k in names:
        m = g == k
        lastk = [(i, last[i]) for i in np.flatnonzero(m) if last[i] >= 200]
        win = np.array([np.arange(L - 199, L + 1) for _, L in lastk]) if lastk else np.zeros((0, 200), int)
        rows = np.array([i for i, _ in lastk], int)
        P = push[rows[:, None], win] if len(rows) else np.zeros((0, 200))
        H = hmag[rows[:, None], win] if len(rows) else np.zeros((0, 200))
        TT = tilt[rows[:, None], win] if len(rows) else np.zeros((0, 200))
        per[k] = dict(share=round(float(m.mean()), 4),
                      depth_below_highest_touch_end_mm=q(depth_end[m]),
                      tip_lateral_from_axis_end_mm=q(np.hypot(tip[w, last, 0], tip[w, last, 1] - 0.456)[m]),
                      est_lateral_err_mm=q(np.hypot(S["ep_obs"][:, 0], S["ep_obs"][:, 1])[m]),
                      t_search_done_s=q(t_search_done[m]), t_seat_s=q(t_seat[m]),
                      last10s_push_N=q(np.nanmedian(P, 1)) if len(P) else None,
                      last10s_share_over_4p5N=round(float(np.nanmean(H > 4.5)), 3) if len(H) else None,
                      last10s_tilt_deg=q(np.nanmedian(TT, 1)) if len(TT) else None,
                      probes=q(((ph[m][:, :-1] == 2) & (ph[m][:, 1:] == 0)).sum(1)))
    res["per_group"] = per
    segs = probe_segments(ph, push, last, g, dt)
    d = [s[1] for s in segs if s[2] == "ongoing" and s[0] == "face_probing"]
    res["face_probing_final_probe_dwell_s"] = dict(n=len(d), q=q(d))
    d = [s[1] for s in segs if s[2] == "sunk" and s[0] == "seated"]
    res["seated_sinking_probe_dwell_s"] = q(d, (50, 75, 90, 95, 99))
    det = {}
    for wp_, w_ in ((1.0, 1.0), (2.0, 2.0), (3.0, 3.0)):
        f1, f2, on2 = detectors(ph, push_m, zt, last, wp_, w_)
        ts = np.where(np.isnan(t_seat), np.inf, t_seat / dt)
        det[f"wp{wp_:g}_w{w_:g}"] = {
            k: dict(d1=round(float((f1[g == k] >= 0).mean()), 3), d2=round(float((f2[g == k] >= 0).mean()), 3),
                    d1_t_s=q(f1[(g == k) & (f1 >= 0)] * dt, (10, 50, 90)),
                    d2_after_search_end_s=q((f2 - on2)[(g == k) & (f2 >= 0)] * dt, (10, 50, 90)),
                    **({"d1_before_seat": round(float(((f1 >= 0) & (f1 < ts))[g == k].mean()), 3),
                        "d2_before_seat": round(float(((f2 >= 0) & (f2 < ts))[g == k].mean()), 3)} if k == "seated" else {}))
            for k in names}
    res["detectors_offline"] = det
    figure(S, g, valid, os.path.join(a.out, "regions_over_time.png"))
    path = os.path.join(a.out, "analysis.json")
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"-> {path}")


def figure(S, g, valid, path):
    """Where each end-state group's episodes are over time: free (|F| < 0.75 N), on the face, in the opening, on the
    panel, seated, ended (slip / void / the episode over)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tip, F, seated = S["tip"], S["F"], S["seated"]
    n, T = tip.shape[:2]
    con = np.linalg.norm(np.nan_to_num(F), axis=-1) > 0.75
    r = np.hypot(tip[..., 0], tip[..., 1] - 0.456)
    reg = np.full((n, T), 1, np.int8)  # 1 opening
    reg[tip[..., 2] > SHELL_TOP_Z] = 2  # face
    reg[(tip[..., 2] < FACE_Z - 1.2) & (r > 10.5)] = 3  # panel
    reg[(r > 10.5) & (tip[..., 2] <= SHELL_TOP_Z)] = 3
    reg[~con] = 0  # free
    reg[seated > 0.5] = 4
    reg[~valid] = 5
    labels = ["free", "in the opening", "on the face", "on the panel", "seated", "ended"]
    colors = ["#d9d9d9", "#257de0", "#f47230", "#f2a600", "#00b894", "#666666"]
    names = ["seated", "face_probing", "face_done", "off_plate", "inside"]
    fig, axs = plt.subplots(1, len(names), figsize=(17, 3.6), sharey=True)
    t = np.arange(T) * STEP_DT
    for ax, k in zip(axs, names):
        m = g == k
        shares = np.stack([(reg[m] == j).mean(0) for j in range(6)])
        ax.stackplot(t, shares, colors=colors, labels=labels, linewidth=0)
        ax.set_title(f"{k} ({m.mean():.1%})", fontsize=10, color="#191919")
        ax.set_xlabel("time [s]", color="#666666")
        ax.set_xlim(0, t[-1])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("share of the group's episodes", color="#666666")
    axs[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle("D2 (model_1400), full pose error: where each end-state group spends its 40 s (policy sweep, 2048 "
                 "worlds, ep 0)", fontsize=10, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def compare(a):
    """Table of pcia_usb_stall.py runs (`--glob`, e.g. 'stall_*_n256_s7_screen1'): seated / slip / void, end states,
    and against `--ref` (default: the none run of the same glob) the worlds gained and lost (paired: the same worlds)."""
    import glob

    files = sorted(glob.glob(os.path.join(a.out, a.glob + ".json")))
    runs = {}
    for f in files:
        r = json.load(open(f))
        z = np.load(f[:-5] + ".npz")
        runs[r["variant"]] = (r, z["outcome"], z["state"])
    ref = a.ref or next((k for k in runs if k == "none"), None)
    ro = runs[ref][1] if ref in runs else None
    hdr = f"{'variant':34s} {'seated':>7s} {'+-se':>5s} {'slip':>6s} {'void':>6s} | " + " ".join(f"{k:>9s}" for k in
                                                                                         ("face", "inside", "off_plate"))
    print(hdr + (f" | vs {ref}: gained lost" if ro is not None else "") + " | worlds D1 D2")
    for k, (r, o, st) in runs.items():
        es = r["end_state"]
        line = (f"{k:34s} {r['seated']:7.3f} {r['se']:5.3f} {r['failed_slip']:6.3f} {r['voided']:6.3f} | "
                + " ".join(f"{es[x]:9.3f}" for x in ("face", "inside", "off_plate")))
        if ro is not None:
            line += f" | {int(((o == 1) & (ro != 1)).sum()):6d} {int(((o != 1) & (ro == 1)).sum()):4d}"
        rc = r.get("recoveries")
        if rc:
            line += f" | {rc['worlds_d1']:.2f} {rc['worlds_d2']:.2f}"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("densify", "analyse", "compare"))
    ap.add_argument("--glob", default="stall_*_n256_s7_screen1")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--fig_only", action="store_true")
    ap.add_argument("--sweep", default=SWEEP)
    ap.add_argument("--modes", default=MODES)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.what == "densify":
        densify(a)
    elif a.what == "analyse":
        analyse(a)
    else:
        compare(a)
