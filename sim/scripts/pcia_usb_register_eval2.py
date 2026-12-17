"""DRAFT, NEVER RUN (agent stopped 2026-12-16 before its smoke test; see docs/pcia_cable_handoff.md item 4).

Registration v2, offline (workstream "registration-v2", docs/pcia_notes/registration_v2.md): the evaluation of
scripts/pcia_usb_register_eval.py (per episode, no mid-episode update; measured plug poses and contact flags from the
true contact force with the env's sensor model; error = where the true tip goes when the measured plug is driven to
the estimate), extended to compare registration models and aggregation rules on the same observations.

Two stages:
  fit      one sweep, its budgets; for each model config (--configs) every guess's converged parameters, its loss on
           the fitting rows and on a larger row set (rescoring), its tip errors; the truth's loss (and that of the
           truth's own basin, refined from it); the v1 Registrar's pick as the reference.  -> <out>/<tag>.npz
  analyse  CPU: aggregation rules x temperatures x gates on the saved candidates -> tables (json + stdout).

    scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_register_eval2.py fit --sweep logs/pcia/usb_sweeps/tap_s4_b0.npz --budgets 18 25
    ./run_usb.sh python scripts/pcia_usb_register_eval2.py analyse --runs logs/pcia/registration_v2/tap_s4_b0.npz

--policy: the D2 sweep's first episode of each world, every row (also after the plug engages: the robot does not know
it did), labelled by the d2-stalls end-state groups (seated, face_probing, face_done, off_plate, inside, early).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

OUT = "logs/pcia/registration_v2"
TIP = (0.0, 0.0, -4.837)
TIP_DEPTH = 4.837
SHELL_TOP_Z = 5.54
DEG = math.pi / 180

# Model configs: name -> RegistrarV2 kwargs (+ "rows": the fitting rows' selection).
CONFIGS = {
    "v1": dict(bias="free6", prior="quad", clamp=1.5, guesses=24, rows="v1"),  # = Registrar (register.py)
    "v1g32": dict(bias="free6", prior="quad", clamp=1.5, guesses=32, rows="v1"),
    "grasp_quad": dict(bias="grasp", prior="quad", clamp=1.5, guesses=32, rows="v1"),
    "grasp_box": dict(bias="grasp", prior="box", clamp=1.0, guesses=32, rows="v1"),
    "grasp_box_fps": dict(bias="grasp", prior="box", clamp=1.0, guesses=32, rows="fps"),
    "free6_box": dict(bias="free6", prior="box", clamp=1.0, guesses=32, rows="v1"),
    "none_box": dict(bias="none", prior="box", clamp=1.0, guesses=32, rows="v1"),
    "grasp_box_g64": dict(bias="grasp", prior="box", clamp=1.0, guesses=64, rows="fps"),
    "grasp_box_rand": dict(bias="grasp", prior="box", clamp=1.0, guesses=32, rows="fps", bias_init="random"),
}


def stats(x):
    x = np.asarray(x, float)
    return dict(median=round(float(np.median(x)), 3), mean=round(float(x.mean()), 3),
                p90=round(float(np.quantile(x, 0.9)), 3), under_1mm=round(float((x < 1).mean()), 3),
                under_2mm=round(float((x < 2).mean()), 3))


# ---- rows ------------------------------------------------------------------------------------------------------

def fps(F, k, start=0):
    """Farthest-point sampling of k rows of features F (n, d)."""
    n = len(F)
    if n <= k:
        return np.arange(n)
    sel = [start]
    d = np.linalg.norm(F - F[start], axis=1)
    for _ in range(k - 1):
        j = int(d.argmax())
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(F - F[j], axis=1))
    return np.sort(np.array(sel))


def pose_feat(rows, c):
    """Measured plug pose features [mm]: position, rotation vector at the plug's length (12 mm/rad)."""
    return np.c_[rows[:, c["meas_x"]:c["meas_x"] + 3], rows[:, c["meas_a"]:c["meas_a"] + 3] * DEG * 12.0]


def pick_rows(rows, c, on, free, n_con, n_free, how):
    ci, fi = np.flatnonzero(on), np.flatnonzero(free)
    if how == "v1":
        if len(ci) > n_con:
            ci = ci[np.linspace(0, len(ci) - 1, n_con).round().astype(int)]
        if len(fi) > n_free:
            z_m = rows[fi, c["meas_z"]]
            low = fi[np.argsort(z_m)[: n_free // 2]]
            rest = np.setdiff1d(fi, low)
            spread = rest[np.linspace(0, len(rest) - 1, n_free - len(low)).round().astype(int)] if len(rest) else rest
            fi = np.r_[low, spread]
        return ci, fi
    # "fps": contacts spread over the measured pose (not time: the plug dwells); free rows: per 1 mm cell of the
    # measured xy, the lowest (a free row is informative where it is low), half the lowest of those, half spread.
    if len(ci) > n_con:
        ci = ci[fps(pose_feat(rows[ci], c), n_con)]
    if len(fi) > n_free:
        P = rows[fi, c["meas_x"]:c["meas_x"] + 3]
        cell = np.floor(P[:, :2]).astype(np.int64)
        key = cell[:, 0] * 100003 + cell[:, 1]
        o = np.lexsort((P[:, 2], key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        cand = fi[o[first]]
        if len(cand) < n_free:  # few cells: top up with the lowest of the rest
            rest = np.setdiff1d(fi, cand)
            cand = np.r_[cand, rest[np.argsort(rows[rest, c["meas_z"]])[: n_free - len(cand)]]]
        zc = rows[cand, c["meas_z"]]
        low = cand[np.argsort(zc)[: n_free // 2]]
        rest = np.setdiff1d(cand, low)
        if len(rest) > n_free - len(low):
            rest = rest[fps(rows[rest, c["meas_x"]:c["meas_x"] + 3], n_free - len(low))]
        fi = np.r_[low, rest]
    return ci, fi


# ---- errors ----------------------------------------------------------------------------------------------------

def tip_error(R, t, RD, tD, tip):
    """Where the true tip goes when the measured plug is driven to (R, t): (X D^-1) tip - tip. Broadcasts over a
    leading guess axis: R (E, G, 3, 3), RD (E, 1, 3, 3)."""
    Ri = RD.mT
    q = (Ri @ (tip - tD)[..., None])[..., 0]
    e = (R @ q[..., None])[..., 0] + t - tip
    Rr = R @ Ri
    tilt = torch.rad2deg(torch.arccos(Rr[..., 2, 2].clamp(-1, 1)))
    return torch.linalg.vector_norm(e[..., :2], dim=-1), e[..., 2], tilt


# ---- fit -------------------------------------------------------------------------------------------------------

def groups_from_rows(X, ci, worlds):
    """d2-stalls' end-state groups (scripts/pcia_usb_stall_analysis.py groups_of) of each world's ep 0, from the
    sweep rows."""
    from scipy.spatial.transform import Rotation

    ep = X[:, ci["ep"]].astype(int)
    w = X[:, ci["world"]].astype(int)
    early = np.zeros(int(w.max()) + 1, bool)
    early[np.unique(w[ep > 0])] = True
    m = ep == 0
    Xm = X[m]
    wm = w[m]
    o = np.lexsort((Xm[:, ci["t"]], wm))
    last_idx = o[np.r_[wm[o][1:] != wm[o][:-1], True]]
    L = Xm[last_idx]
    lw = wm[last_idx]
    Rt = Rotation.from_rotvec(np.deg2rad(L[:, [ci["a"], ci["b"], ci["c"]]])).as_matrix()
    tip = L[:, [ci["x"], ci["y"], ci["z"]]] - Rt[:, :, 2] * TIP_DEPTH
    inside = (np.abs(tip[:, 0]) < 6.6) & (np.abs(tip[:, 1] - 0.456) < 3.0)
    g = np.full(len(L), "off_plate", object)
    g[inside] = "inside"
    face = tip[:, 2] > SHELL_TOP_Z
    ph = L[:, ci["phase"]]
    g[face & (ph != 3)] = "face_probing"
    g[face & (ph == 3)] = "face_done"
    g[(L[:, ci["seated"]] > 0.5) & ~early[lw]] = "seated"
    g[early[lw]] = "early"
    lookup = dict(zip(lw.tolist(), g.tolist()))
    tlast = dict(zip(lw.tolist(), (L[:, ci["t"]]).tolist()))
    return np.array([lookup.get(int(x), "none") for x in worlds], object), np.array([tlast.get(int(x), -1) for x in worlds])


def fit(a):
    from cable_assembly_sim.pcia.clearance import Clearance, so3_exp, so3_log
    from cable_assembly_sim.pcia.register import Registrar
    from cable_assembly_sim.pcia.register_v2 import RegistrarV2

    dev = "cuda:0"
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    t_start = time.time()
    C = Clearance(dev, n_plug=a.points, n_sock=a.points)
    tip = torch.tensor(TIP, device=dev)
    z = np.load(a.sweep)
    cols = [str(x) for x in z["cols"]]
    ci = {k: i for i, k in enumerate(cols)}
    X = z["rows"]
    dt = float(z["step_dt"])
    E_tab = {k[3:]: z[k] for k in z.files if k.startswith("ep_")}
    del z
    if a.policy:
        ok = (E_tab["ep"] == 0) & (E_tab["t_upd"] < 0)
    else:
        ok = E_tab["t_upd"] < 0
    eps = np.flatnonzero(ok)
    if a.policy:
        # Every failure (not seated at the end of ep 0) and a sample of `seated_sample` seated episodes.
        group, t_last = groups_from_rows(X, ci, E_tab["world"][eps])
        u, n = np.unique(group, return_counts=True)
        print("groups (all ep 0):", dict(zip(u.tolist(), (n / len(group)).round(3).tolist())), flush=True)
        st = np.flatnonzero(group == "seated")
        keep = np.r_[np.flatnonzero(group != "seated"), rng.choice(st, min(a.seated_sample, len(st)), replace=False)]
        if a.episodes < len(keep):
            keep = rng.choice(keep, a.episodes, replace=False)
        keep = np.sort(keep)
        eps, group, t_last = eps[keep], group[keep], t_last[keep]
    else:
        sel = rng.choice(len(eps), min(a.episodes, len(eps)), replace=False) if a.episodes < len(eps) else np.arange(len(eps))
        eps = eps[sel]
        group = np.full(len(eps), "", object)
        t_last = np.full(len(eps), -1.0)
    worlds, epn = E_tab["world"][eps], E_tab["ep"][eps]
    print(f"{len(eps)} episodes; loaded {X.shape} ({time.time() - t_start:.0f} s)", flush=True)

    key = X[:, ci["world"]].astype(np.int64) * 100000 + X[:, ci["ep"]].astype(np.int64)
    order = np.lexsort((X[:, ci["t"]], key))
    ks = key[order]
    keys = np.unique(ks)
    starts = np.r_[np.searchsorted(ks, keys), len(ks)]
    del key, ks

    def episode_rows(w, e):
        j = np.searchsorted(keys, w * 100000 + e)
        if j >= len(keys) or keys[j] != w * 100000 + e:
            return None
        return order[starts[j]:starts[j + 1]]

    # Per episode once: all its rows (to the largest budget), the measured force (one noise draw for every budget).
    ep_rows = []
    for w, e in zip(worlds, epn):
        r = episode_rows(int(w), int(e))
        rows = X[r]
        tt = rows[:, ci["t"]] * dt
        rows = rows[tt <= max(a.budgets)]
        Fm = rows[:, ci["wx"]:ci["wx"] + 3] + rng.normal(size=(len(rows), 3)) * 0.3 + rng.uniform(-0.3, 0.3, 3)
        ep_rows.append((rows, np.linalg.norm(Fm, axis=1)))
    del X, order
    obs0 = torch.tensor(E_tab["obs"][eps], dtype=torch.float32, device=dev)
    D6 = torch.tensor(E_tab["D"][eps], dtype=torch.float32, device=dev)
    R0, t0 = so3_exp(obs0[:, 3:] * DEG), obs0[:, :3]
    RD, tD = so3_exp(D6[:, 3:] * DEG), D6[:, :3]
    U = E_tab["err"][eps][:, :4] * np.array([3.0, 3.0, 0.052, 0.052])  # grasp knowledge error [mm, mm, rad, rad]
    lat0, z0, tilt0 = tip_error(R0, t0, RD, tD, tip)
    configs = [c for c in a.configs.split(";") if c]

    save = dict(group=group.astype(str), world=worlds, ep=epn, seated_end=E_tab["seated_end"][eps], t_last=t_last,
                lat0=lat0.cpu().numpy(), z0=z0.cpu().numpy(), tilt0=tilt0.cpu().numpy(),
                obs=E_tab["obs"][eps], D=E_tab["D"][eps], err=E_tab["err"][eps])
    summary = {}
    for B in a.budgets:
        # Observations at this budget.
        sets = {}
        n_c, n_f, engaged = [], [], []
        for how in sorted({CONFIGS[c].get("rows", "v1") for c in configs} | ({"big"} if a.rescore else set())):
            Ri, ti, con, free = [], [], [], []
            N = a.n_big if how == "big" else a.n_con + a.n_free
            for rows, fmag in ep_rows:
                tt = rows[:, ci["t"]] * dt
                eng = np.flatnonzero(rows[:, ci["engaged"]] > 0.5)
                t_eng = tt[eng[0]] if len(eng) else np.inf
                m = tt <= B
                if not a.all_rows:
                    m &= tt < t_eng
                rr, ff = rows[m], fmag[m]
                on = ff > a.f_on
                for _ in range(a.persist - 1):
                    on = on & np.r_[False, on[:-1]]
                if how == "big":
                    k_c = a.n_big * 2 // 3
                    cI, fI = pick_rows(rr, ci, on, ff < a.f_off, k_c, N - min(k_c, int(on.sum())), "fps")
                else:
                    cI, fI = pick_rows(rr, ci, on, ff < a.f_off, a.n_con, a.n_free, how)
                pick = np.r_[cI, fI]
                P = np.zeros((N, 6), np.float32)
                P[:len(pick)] = rr[pick, ci["meas_x"]:ci["meas_x"] + 6]
                cm, fm = np.zeros(N, bool), np.zeros(N, bool)
                cm[:len(cI)], fm[len(cI):len(pick)] = True, True
                Pt = torch.tensor(P, device=dev)
                Ri.append(so3_exp(Pt[:, 3:] * DEG)), ti.append(Pt[:, :3])
                con.append(torch.tensor(cm, device=dev)), free.append(torch.tensor(fm, device=dev))
            sets[how] = (torch.stack(Ri), torch.stack(ti), torch.stack(con), torch.stack(free))
        for rows, fmag in ep_rows:
            tt = rows[:, ci["t"]] * dt
            eng = np.flatnonzero(rows[:, ci["engaged"]] > 0.5)
            engaged.append(len(eng) > 0 and tt[eng[0]] <= B)
            m = tt <= B
            if not a.all_rows:
                m &= tt < (tt[eng[0]] if len(eng) else np.inf)
            ff = fmag[m]
            on = ff > a.f_on
            for _ in range(a.persist - 1):
                on = on & np.r_[False, on[:-1]]
            n_c.append(int(on.sum())), n_f.append(int((ff < a.f_off).sum()))
        bt = f"{B:g}"
        save[f"{bt}_n_con"], save[f"{bt}_n_free"], save[f"{bt}_engaged"] = np.array(n_c), np.array(n_f), np.array(engaged)
        summary[bt] = {}
        for cname in configs:
            cfg = dict(CONFIGS[cname])
            how = cfg.pop("rows", "v1")
            t1 = time.time()
            Ri, ti, con, free = sets[how]
            reg = RegistrarV2(C, iters=a.iters, seed=a.seed, **cfg)
            th, Ls, ecs, efs, tips = [], [], [], [], []
            for s in range(0, len(eps), a.chunk):
                sl = slice(s, s + a.chunk)
                cnd = reg.fit_candidates(R0[sl], t0[sl], Ri[sl], ti[sl], con[sl], free[sl])
                th.append(cnd["theta"]), Ls.append(cnd["loss"]), ecs.append(cnd["e_con"]), efs.append(cnd["e_free"])
                tips.append(cnd["tip"])
            th, L, ec, ef, tp = (torch.cat(x) for x in (th, Ls, ecs, efs, tips))
            secs = time.time() - t1
            Rg, tg = reg.target(th, R0, t0)
            lat, zz, tl = tip_error(Rg, tg, RD[:, None], tD[:, None], tip)
            out = {f"{bt}_{cname}_{k}": v.cpu().numpy() for k, v in dict(theta=th, loss=L, e_con=ec, e_free=ef, tip=tp,
                                                                           lat=lat, z=zz, tilt=tl).items()}
            # The truth: the true socket and bias in this config's parameters (grasp: exact; free6: D itself;
            # none: the socket alone), its loss, and the loss of its own basin (refined from it).
            Ut = torch.tensor(U, dtype=torch.float32, device=dev)
            soc = torch.cat((-t0, so3_log(R0.mT)), -1)
            if cfg.get("bias") == "grasp":
                th_t = torch.cat((soc, Ut), -1)
            elif cfg.get("bias") == "none":
                th_t = soc
            else:
                th_t = torch.cat((soc, tD, so3_log(RD)), -1)
            th_t = th_t[:, None]
            with torch.no_grad():
                Lt, ect, eft = [], [], []
                for s in range(0, len(eps), a.chunk):
                    sl = slice(s, s + a.chunk)
                    r_ = reg.score(th_t[sl], R0[sl], t0[sl], Ri[sl], ti[sl], con[sl], free[sl])
                    Lt.append(r_[0][:, 0]), ect.append(r_[1][:, 0]), eft.append(r_[2][:, 0])
            Lt, ect, eft = torch.cat(Lt), torch.cat(ect), torch.cat(eft)
            thb = torch.cat([reg.refine(th_t[s:s + a.chunk], R0[s:s + a.chunk], t0[s:s + a.chunk], Ri[s:s + a.chunk],
                                        ti[s:s + a.chunk], con[s:s + a.chunk], free[s:s + a.chunk], iters=40,
                                        lr=(0.1, 0.01)) for s in range(0, len(eps), a.chunk)])
            with torch.no_grad():
                Lb = torch.cat([reg.score(thb[s:s + a.chunk], R0[s:s + a.chunk], t0[s:s + a.chunk], Ri[s:s + a.chunk],
                                          ti[s:s + a.chunk], con[s:s + a.chunk], free[s:s + a.chunk])[0][:, 0]
                                for s in range(0, len(eps), a.chunk)])
                Rb, tb = reg.target(thb, R0, t0)
                latb = tip_error(Rb, tb, RD[:, None], tD[:, None], tip)[0][:, 0]
            out.update({f"{bt}_{cname}_truth_loss": Lt.cpu().numpy(), f"{bt}_{cname}_truth_econ": ect.cpu().numpy(),
                        f"{bt}_{cname}_truth_efree": eft.cpu().numpy(), f"{bt}_{cname}_basin_loss": Lb.cpu().numpy(),
                        f"{bt}_{cname}_basin_lat": latb.cpu().numpy()})
            if a.rescore:
                Rb_, tb_, cb_, fb_ = sets["big"]
                with torch.no_grad():
                    parts = [reg.score(th[s:s + a.chunk], R0[s:s + a.chunk], t0[s:s + a.chunk], Rb_[s:s + a.chunk],
                                       tb_[s:s + a.chunk], cb_[s:s + a.chunk], fb_[s:s + a.chunk])
                             for s in range(0, len(eps), a.chunk)]
                    out[f"{bt}_{cname}_rloss"] = torch.cat([p[0] for p in parts]).cpu().numpy()
                    out[f"{bt}_{cname}_recon"] = torch.cat([p[1] for p in parts]).cpu().numpy()
                    tparts = [reg.score(th_t[s:s + a.chunk], R0[s:s + a.chunk], t0[s:s + a.chunk], Rb_[s:s + a.chunk],
                                        tb_[s:s + a.chunk], cb_[s:s + a.chunk], fb_[s:s + a.chunk])
                              for s in range(0, len(eps), a.chunk)]
                    out[f"{bt}_{cname}_truth_rloss"] = torch.cat([p[0][:, 0] for p in tparts]).cpu().numpy()
            save.update(out)
            best = L.argmin(1)
            i = torch.arange(len(eps), device=dev)
            lat_min = lat[i, best]
            worse = (lat_min > lat0 + 0.5).float().mean()
            near = (lat < 1.0).float().amax(1).mean()
            s_ = stats(lat_min.cpu())
            summary[bt][cname] = dict(min_pick=s_, worse_than_prior=round(float(worse), 3), any_guess_under_1mm=round(float(near), 3),
                                      truth_loss_median=round(float(Lt.median()), 4), truth_econ_median=round(float(ect.median()), 4),
                                      basin_loss_median=round(float(Lb.median()), 4), found_loss_median=round(float(L[i, best].median()), 4),
                                      truth_basin_beats_found=round(float((Lb < L[i, best] - 1e-4).float().mean()), 3),
                                      basin_lat_median=round(float(latb.median()), 3), fit_s_per_ep=round(secs / len(eps), 3))
            print(f"[{bt} s] {cname:16s} min-pick lateral median {s_['median']:.2f} p90 {s_['p90']:.2f} <1 {s_['under_1mm']:.2f} "
                  f"<2 {s_['under_2mm']:.2f} worse {float(worse):.2f} | any guess <1 mm {float(near):.2f} | loss found "
                  f"{float(L[i, best].median()):.4f} truth {float(Lt.median()):.4f} (econ {float(ect.median()):.4f}) basin "
                  f"{float(Lb.median()):.4f}, basin beats found {summary[bt][cname]['truth_basin_beats_found']:.2f} "
                  f"({secs / len(eps):.2f} s/ep)", flush=True)
        if a.v1_check:
            reg1 = Registrar(C, guesses=24, iters=a.iters, seed=a.seed)
            Ri, ti, con, free = sets["v1"]
            Re, te = [], []
            for s in range(0, len(eps), a.chunk):
                sl = slice(s, s + a.chunk)
                r_ = reg1.fit(R0[sl], t0[sl], Ri[sl], ti[sl], con[sl], free[sl])
                Re.append(r_[0]), te.append(r_[1])
            lat1 = tip_error(torch.cat(Re), torch.cat(te), RD, tD, tip)[0]
            save[f"{bt}_v1ref_lat"] = lat1.cpu().numpy()
            summary[bt]["v1ref"] = stats(lat1.cpu())
            print(f"[{bt} s] v1 Registrar: {summary[bt]['v1ref']}", flush=True)
        print(f"[{bt} s] prior: {stats(lat0.cpu())}; contacts median {np.median(n_c):.0f}, free {np.median(n_f):.0f}",
              flush=True)
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(a.sweep).rsplit(".", 1)[0] + a.tag
    np.savez(os.path.join(a.out, f"{tag}.npz"), **save)
    json.dump(dict(params=vars(a), summary=summary, secs=round(time.time() - t_start)),
              open(os.path.join(a.out, f"{tag}_fit.json"), "w"), indent=1)
    print(f"-> {a.out}/{tag}.npz ({time.time() - t_start:.0f} s)", flush=True)


# ---- analyse ---------------------------------------------------------------------------------------------------

TEMPS = (0.002, 0.005, 0.01, 0.02, 0.05)
GATES = {
    "none": None,
    "mass0.5": dict(mass=0.5),
    "mass0.7": dict(mass=0.7),
    "spread2": dict(spread=2.0),
    "spread3": dict(spread=3.0),
    "support0.005": dict(support=0.005),
    "support0.01": dict(support=0.01),
    "support0.02": dict(support=0.02),
}


def _rules():
    yield "min", dict(rule="min", temp=0.01, radius=1.0), "none"
    for T in TEMPS:
        yield f"mean_T{T:g}", dict(rule="mean", temp=T, radius=1.0), "none"
        for r in (1.0, 2.0):
            for g in GATES:
                yield f"mode_T{T:g}_r{r:g}", dict(rule="mode", temp=T, radius=r), g
    for g in GATES:
        if g != "none":
            yield "min", dict(rule="min", temp=0.01, radius=1.0), g


def evaluate(reg, th, loss, tip, R0, t0, RD, tD, lat0, agg, gate):
    """One aggregation of saved candidates -> per-episode lateral, |z|, tilt errors, gated flags."""
    thc, diag = reg.aggregate(th, loss, tip, R0, t0, gate=GATES[gate], **agg)
    R, t = reg.target(thc[:, None], R0, t0)
    lat, zz, tl = tip_error(R[:, 0], t[:, 0], RD, tD, reg.tip)
    return lat, zz.abs(), tl, diag


def metrics(lat, lat0, zz, tl, gated=None, mask=None):
    m = np.ones(len(lat), bool) if mask is None else mask
    lat, lat0 = np.asarray(lat)[m], np.asarray(lat0)[m]
    d = stats(lat)
    d["worse"] = round(float((lat > lat0 + 0.5).mean()), 3)
    d["better"] = round(float((lat < lat0 - 0.5).mean()), 3)
    d["z_median"] = round(float(np.median(np.asarray(zz)[m])), 3)
    d["tilt_median"] = round(float(np.median(np.asarray(tl)[m])), 3)
    if gated is not None:
        d["gated"] = round(float(np.asarray(gated)[m].mean()), 3)
    d["n"] = int(m.sum())
    return d


def analyse(a):
    from cable_assembly_sim.pcia.clearance import so3_exp
    from cable_assembly_sim.pcia.register_v2 import RegistrarV2

    allres = {}
    for path in a.runs:
        z = dict(np.load(path, allow_pickle=True))
        obs, D = torch.tensor(z["obs"], dtype=torch.float32), torch.tensor(z["D"], dtype=torch.float32)
        R0, t0 = so3_exp(obs[:, 3:] * DEG), obs[:, :3]
        RD, tD = so3_exp(D[:, 3:] * DEG), D[:, :3]
        lat0 = z["lat0"]
        group = z["group"].astype(str)
        keys = sorted({k.rsplit("_theta", 1)[0] for k in z if k.endswith("_theta")})
        res = {}
        for k in keys:
            bt, cname = k.split("_", 1)
            cfg = {kk: v for kk, v in CONFIGS[cname].items() if kk not in ("rows", "guesses")}
            reg = RegistrarV2(None, device="cpu", **cfg)
            th, tip = torch.tensor(z[f"{k}_theta"]), torch.tensor(z[f"{k}_tip"])
            scores = {"fit": torch.tensor(z[f"{k}_loss"])}
            if f"{k}_rloss" in z:
                scores["rescored"] = torch.tensor(z[f"{k}_rloss"])
            r = {"prior": metrics(lat0, lat0, np.abs(z["z0"]), z["tilt0"])}
            for sname, L in scores.items():
                for rname, agg, gate in _rules():
                    lat, zz, tl, diag = evaluate(reg, th, L, tip, R0, t0, RD, tD, torch.tensor(lat0), agg, gate)
                    name = f"{sname}|{rname}|{gate}"
                    r[name] = metrics(lat.numpy(), lat0, zz.numpy(), tl.numpy(), diag["gated"].numpy())
                    if group.any() and len(set(group)) > 1:
                        r[name]["by_group"] = {g: metrics(lat.numpy(), lat0, zz.numpy(), tl.numpy(), mask=group == g)
                                               for g in sorted(set(group))}
            res[k] = r
            base = r["fit|min|none"]
            best = sorted((v["median"] + v["p90"] / 4 + 10 * v["worse"], n) for n, v in r.items() if n != "prior")[:5]
            print(f"== {os.path.basename(path)} {k}: prior median {r['prior']['median']:.2f} p90 {r['prior']['p90']:.2f}; "
                  f"min-pick {base['median']:.2f} / {base['p90']:.2f} / <1 {base['under_1mm']:.2f} / <2 "
                  f"{base['under_2mm']:.2f} / worse {base['worse']:.2f}", flush=True)
            for _, n in best:
                v = r[n]
                print(f"   {n:40s} median {v['median']:.2f} p90 {v['p90']:.2f} <1 {v['under_1mm']:.2f} <2 "
                      f"{v['under_2mm']:.2f} worse {v['worse']:.2f} gated {v.get('gated', 0):.2f}", flush=True)
        allres[os.path.basename(path)] = res
    out = a.out or os.path.join(os.path.dirname(a.runs[0]), "analysis_" + "_".join(
        os.path.basename(p).rsplit(".", 1)[0] for p in a.runs) + ".json")
    json.dump(allres, open(out, "w"), indent=1)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--sweep", required=True)
    f.add_argument("--budgets", type=float, nargs="+", default=[18, 25])
    f.add_argument("--episodes", type=int, default=256)
    f.add_argument("--configs", default="v1;grasp_box")
    f.add_argument("--n_con", type=int, default=48)
    f.add_argument("--n_free", type=int, default=48)
    f.add_argument("--n_big", type=int, default=384, help="rows for rescoring (0: none)")
    f.add_argument("--rescore", action="store_true")
    f.add_argument("--f_on", type=float, default=1.5)
    f.add_argument("--persist", type=int, default=2)
    f.add_argument("--f_off", type=float, default=0.5)
    f.add_argument("--iters", type=int, default=80)
    f.add_argument("--chunk", type=int, default=32)
    f.add_argument("--points", type=int, default=1200)
    f.add_argument("--all_rows", action="store_true")
    f.add_argument("--policy", action="store_true", help="D2 sweep: ep 0 per world, groups (implies --all_rows)")
    f.add_argument("--seated_sample", type=int, default=256, help="--policy: seated episodes kept (all failures are)")
    f.add_argument("--v1_check", action="store_true", help="also run register.Registrar itself")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--tag", default="")
    f.add_argument("--out", default=OUT)
    an = sp.add_parser("analyse")
    an.add_argument("--runs", nargs="+", required=True)
    an.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "fit":
        if a.policy:
            a.all_rows = True
        fit(a)
    else:
        analyse(a)


if __name__ == "__main__":
    main()
