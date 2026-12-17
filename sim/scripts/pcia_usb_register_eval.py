"""Idea 1, checked without a policy: how well contact registration (cable_assembly_sim.pcia.register) locates the
socket from the contacts of the peck search or the tap localisation, on the simulated sweeps
(scripts/pcia_usb_sweeps.py), against the prior estimate and the env's own tap fit.

Per episode (no mid-episode estimate update) and time budget: the observations are the rows up to the budget and
before the plug first engages the opening (once it is in, localisation no longer matters). Each row: the plug as the
in-hand camera measures it (robot frame) and whether it touched, from the contact force with the env's sensor model
(0.3 N noise a step, 0.3 N bias an episode): contact above f_on, free below f_off. Up to n_con contact rows (spread
over time) and n_free free rows (half the lowest, half spread) per episode.

Truth: X_true = D, the measured plug's pose when the true plug is seated (the socket is the world's origin; D the
camera's bias = the grasp's knowledge error). Error of an estimate X: where the true plug's tip goes when the measured
plug is driven to X, (X D^-1) tip - tip, in the socket frame: lateral (xy), height (z), and the axis's tilt.

    ./run_usb.sh python scripts/pcia_usb_register_eval.py --sweep <file.npz> [--budgets 5 10 15 25] [--episodes 512]
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from cable_assembly_sim.pcia.clearance import Clearance, so3_exp, so3_log
from cable_assembly_sim.pcia.register import Registrar

TIP = (0.0, 0.0, -4.837)
"""The tip's centre in the plug frame [mm]."""


def Rt_from(pose6, dev):
    P = torch.as_tensor(np.asarray(pose6), dtype=torch.float32, device=dev)
    return so3_exp(torch.deg2rad(P[..., 3:])), P[..., :3]


def tip_error(R, t, RD, tD, tip):
    """Where the true tip goes when the measured plug is driven to (R, t): (X D^-1) tip - tip."""
    Ri = RD.mT
    q = (Ri @ (tip - tD)[..., None])[..., 0]  # D^-1 tip
    e = (R @ q[..., None])[..., 0] + t - tip
    Rr = R @ Ri
    tilt = torch.rad2deg(torch.arccos(Rr[..., 2, 2].clamp(-1, 1)))
    return torch.linalg.vector_norm(e[..., :2], dim=-1), e[..., 2], tilt


def yaw_error(R, RD):
    """|The true plug's turn about the socket axis| [deg] when the measured plug is driven to R."""
    Rr = R @ RD.mT
    return torch.rad2deg(torch.atan2(Rr[..., 1, 0] - Rr[..., 0, 1], Rr[..., 0, 0] + Rr[..., 1, 1])).abs()


def stats(x):
    x = np.asarray(x, float)
    return dict(median=round(float(np.median(x)), 3), mean=round(float(x.mean()), 3),
                p90=round(float(np.quantile(x, 0.9)), 3), under_1mm=round(float((x < 1).mean()), 3),
                under_2mm=round(float((x < 2).mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, nargs="+")
    ap.add_argument("--budgets", type=float, nargs="+", default=[5, 10, 15, 25])
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--n_con", type=int, default=48)
    ap.add_argument("--n_free", type=int, default=48)
    ap.add_argument("--f_on", type=float, default=1.5)
    ap.add_argument("--persist", type=int, default=2, help="steps the force must stay over f_on")
    ap.add_argument("--trim", type=float, default=1.0, help="share of contact rows the loss keeps (best fitting)")
    ap.add_argument("--f_off", type=float, default=0.5)
    ap.add_argument("--guesses", type=int, default=24)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--points", type=int, default=1200, help="plug and socket points each, in the clearance")
    ap.add_argument("--no_bias", action="store_true", help="estimate the socket alone (not the in-hand bias)")
    ap.add_argument("--all_rows", action="store_true", help="also use rows after the plug engaged the opening")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda:0"
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    t_start = time.time()
    C = Clearance(dev, n_plug=a.points, n_sock=a.points)
    reg = Registrar(C, guesses=a.guesses, iters=a.iters, seed=a.seed, estimate_bias=not a.no_bias, trim=a.trim)
    tip = torch.tensor(TIP, device=dev)

    # Episodes: (file, world, ep) with no update, from their start.
    eps = []
    data = []
    for fi, f in enumerate(a.sweep):
        z = np.load(f)
        cols = list(z["cols"])
        X = z["rows"]
        data.append((X, cols, float(z["step_dt"])))
        ok = z["ep_t_upd"] < 0
        for j in np.flatnonzero(ok):
            eps.append((fi, int(z["ep_world"][j]), int(z["ep_ep"][j]), z["ep_obs"][j], z["ep_D"][j]))
    sel = rng.choice(len(eps), min(a.episodes, len(eps)), replace=False)
    eps = [eps[i] for i in sel]
    print(f"{len(eps)} episodes from {len(a.sweep)} files", flush=True)

    # Index each file's rows by episode.
    index = []
    for X, cols, dt in data:
        key = X[:, cols.index("world")].astype(np.int64) * 100000 + X[:, cols.index("ep")].astype(np.int64)
        order = np.lexsort((X[:, cols.index("t")], key))
        ks = key[order]
        starts = np.searchsorted(ks, np.unique(ks))
        index.append(dict(order=order, keys=np.unique(ks), starts=np.r_[starts, len(ks)]))

    def episode_rows(fi, w, e):
        ix = index[fi]
        j = np.searchsorted(ix["keys"], w * 100000 + e)
        if j >= len(ix["keys"]) or ix["keys"][j] != w * 100000 + e:
            return None
        return ix["order"][ix["starts"][j]:ix["starts"][j + 1]]

    results = {}
    per_ep = {}
    for B in a.budgets:
        RO, tO, RDs, tDs, Ri, ti, con, free, n_c, n_f, est_tap, engaged_by = [], [], [], [], [], [], [], [], [], [], [], []
        for fi, w, e, obs, D in eps:
            X, cols, dt = data[fi]
            r = episode_rows(fi, w, e)
            c = {k: i for i, k in enumerate(cols)}
            rows = X[r]
            tt = rows[:, c["t"]] * dt
            eng = np.flatnonzero(rows[:, c["engaged"]] > 0.5)
            t_eng = tt[eng[0]] if len(eng) else np.inf
            engaged_by.append(t_eng <= B)
            m = tt <= B
            if not a.all_rows:
                m &= tt < t_eng
            rows = rows[m]
            Fm = rows[:, c["wx"]:c["wx"] + 3] + rng.normal(size=(len(rows), 3)) * 0.3 + rng.uniform(-0.3, 0.3, 3)
            fmag = np.linalg.norm(Fm, axis=1)
            on = fmag > a.f_on
            for _ in range(a.persist - 1):  # contact only once the force stays up: one step over the threshold can be noise
                on = on & np.r_[False, on[:-1]]
            ci, fi_ = np.flatnonzero(on), np.flatnonzero(fmag < a.f_off)
            if len(ci) > a.n_con:
                ci = ci[np.linspace(0, len(ci) - 1, a.n_con).round().astype(int)]
            if len(fi_) > a.n_free:
                z_m = rows[fi_, c["meas_z"]]
                low = fi_[np.argsort(z_m)[: a.n_free // 2]]
                rest = np.setdiff1d(fi_, low)
                spread = rest[np.linspace(0, len(rest) - 1, a.n_free - len(low)).round().astype(int)] if len(rest) else rest
                fi_ = np.r_[low, spread]
            pick = np.r_[ci, fi_]
            N = a.n_con + a.n_free
            P = np.zeros((N, 6), np.float32)
            P[:len(pick)] = rows[pick, c["meas_x"]:c["meas_x"] + 6]
            cm, fm = np.zeros(N, bool), np.zeros(N, bool)
            cm[:len(ci)], fm[len(ci):len(pick)] = True, True
            R_, t_ = Rt_from(P, dev)
            Ri.append(R_), ti.append(t_), con.append(torch.tensor(cm, device=dev)), free.append(torch.tensor(fm, device=dev))
            R0, t0 = Rt_from(obs, dev)
            RD, tD = Rt_from(D, dev)
            RO.append(R0), tO.append(t0), RDs.append(RD), tDs.append(tD)
            n_c.append(len(ci)), n_f.append(len(fi_))
            if "est_x" in c and len(rows):
                est_tap.append(rows[-1, c["est_x"]:c["est_x"] + 6])
            else:
                est_tap.append(np.asarray(obs))
        RO, tO, RDs, tDs = torch.stack(RO), torch.stack(tO), torch.stack(RDs), torch.stack(tDs)
        Ri, ti, con, free = torch.stack(Ri), torch.stack(ti), torch.stack(con), torch.stack(free)
        t0_ = time.time()
        Re, te, loss, econ = [], [], [], []
        for s in range(0, len(eps), a.chunk):
            sl = slice(s, s + a.chunk)
            r_ = reg.fit(RO[sl], tO[sl], Ri[sl], ti[sl], con[sl], free[sl])
            Re.append(r_[0]), te.append(r_[1]), loss.append(r_[2]), econ.append(r_[3])
        Re, te, loss, econ = torch.cat(Re), torch.cat(te), torch.cat(loss), torch.cat(econ)
        secs = time.time() - t0_
        lat0, z0, tilt0 = tip_error(RO, tO, RDs, tDs, tip)
        lat1, z1, tilt1 = tip_error(Re, te, RDs, tDs, tip)
        # Diagnosis of the misses: the loss at the TRUE socket and bias. Below the found solution's: the search
        # missed it; not below: the observations fit a wrong pose as well (ambiguity, or the model's error).
        d_true = torch.cat((-tO, so3_log(RO.mT), tDs, so3_log(RDs)), -1)
        with torch.no_grad():
            lt = torch.cat([reg._loss(d_true[s:s + a.chunk, None], RO[s:s + a.chunk], tO[s:s + a.chunk], Ri[s:s + a.chunk],
                                      ti[s:s + a.chunk], con[s:s + a.chunk], free[s:s + a.chunk])[0][:, 0]
                            for s in range(0, len(eps), a.chunk)])
        yaw0, yaw1, yaw2 = yaw_error(RO, RDs), yaw_error(Re, RDs), yaw_error(Rtap, RDs) if False else yaw_error(RO, RDs)
        print(f"  yaw error median: prior {yaw0.median():.2f}, registration {yaw1.median():.2f} deg", flush=True)
        miss = lat1 > 2.0
        search_miss = miss & (lt < loss - 1e-3)
        diag = dict(miss_over_2mm=round(float(miss.float().mean()), 3),
                    of_which_search=round(float(search_miss.float().sum() / miss.float().sum().clamp_min(1)), 3),
                    loss_true_median=round(float(lt.median()), 4), loss_found_median=round(float(loss.median()), 4))
        print(f"  misses (> 2 mm): {diag['miss_over_2mm']:.2f}, of which the truth scores better (search): "
              f"{diag['of_which_search']:.2f}; loss at truth {diag['loss_true_median']}, found {diag['loss_found_median']}",
              flush=True)
        Rtap, ttap = Rt_from(np.stack(est_tap), dev)
        lat2, z2, tilt2 = tip_error(Rtap, ttap, RDs, tDs, tip)
        enough = torch.tensor(n_c, device=dev) >= 3
        res = dict(budget_s=B, episodes=len(eps), engaged_by_budget=round(float(np.mean(engaged_by)), 3),
                   contacts_median=float(np.median(n_c)), free_median=float(np.median(n_f)),
                   with_3plus_contacts=round(float(enough.float().mean()), 3), fit_s_per_episode=round(secs / len(eps), 3),
                   prior=dict(lateral_mm=stats(lat0.cpu()), abs_z_mm=stats(z0.abs().cpu()), tilt_deg=stats(tilt0.cpu())),
                   registration=dict(lateral_mm=stats(lat1.cpu()), abs_z_mm=stats(z1.abs().cpu()), tilt_deg=stats(tilt1.cpu())),
                   env_estimate_at_budget=dict(lateral_mm=stats(lat2.cpu()), abs_z_mm=stats(z2.abs().cpu()),
                                               tilt_deg=stats(tilt2.cpu())),
                   registration_3plus_contacts=dict(lateral_mm=stats(lat1[enough].cpu()), abs_z_mm=stats(z1[enough].abs().cpu()),
                                                    tilt_deg=stats(tilt1[enough].cpu())),
                   contact_residual_mm=stats(econ.cpu()), diagnosis=diag,
                   yaw_deg=dict(prior=stats(yaw0.cpu()), registration=stats(yaw1.cpu())))
        results[f"{B:g}s"] = res
        per_ep[f"{B:g}"] = dict(lat0=lat0.cpu().numpy(), lat1=lat1.cpu().numpy(), lat2=lat2.cpu().numpy(),
                                z0=z0.cpu().numpy(), z1=z1.cpu().numpy(), tilt0=tilt0.cpu().numpy(),
                                tilt1=tilt1.cpu().numpy(), n_con=np.array(n_c), loss=loss.cpu().numpy())
        print(f"budget {B:g} s: contacts {res['contacts_median']:.0f}, free {res['free_median']:.0f}, engaged "
              f"{res['engaged_by_budget']:.2f} | lateral tip error median prior {res['prior']['lateral_mm']['median']:.2f} "
              f"-> registration {res['registration']['lateral_mm']['median']:.2f} mm (env {res['env_estimate_at_budget']['lateral_mm']['median']:.2f}); "
              f"<1 mm {res['registration']['lateral_mm']['under_1mm']:.2f}; |z| {res['prior']['abs_z_mm']['median']:.2f} -> "
              f"{res['registration']['abs_z_mm']['median']:.2f}; tilt {res['prior']['tilt_deg']['median']:.2f} -> "
              f"{res['registration']['tilt_deg']['median']:.2f} deg ({secs / len(eps):.2f} s/ep)", flush=True)
    out = a.out or os.path.join(os.path.dirname(a.sweep[0]), "register_eval")
    os.makedirs(out, exist_ok=True)
    tag = "_".join(os.path.basename(f).rsplit(".", 1)[0] for f in a.sweep) + ("_all" if a.all_rows else "") + ("_nobias" if a.no_bias else "") + a.tag
    json.dump(dict(params=vars(a), results=results, secs=time.time() - t_start), open(os.path.join(out, f"{tag}.json"), "w"), indent=1)
    np.savez(os.path.join(out, f"{tag}.npz"), **{f"{b}_{k}": v for b, d in per_ep.items() for k, v in d.items()})
    print(f"-> {out}/{tag}.json ({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
