"""Nominal and adverse contact modes of the cable-held USB-A insertion, recovery motions for the adverse ones, and the
mode graph, from scripts/pcia_usb_modes.py's clustering (RCIM paper Sec. 5.4, "Nominal and adverse contact modes",
"Recovery trajectories"; Sec. 3.2, "Mode graph").

Assembly trajectory tau*: the plug straight down the socket axis, from 15 mm above seated (p = 0) to seated (p = 1).
Test, per mode, on up to 400 of its samples (the paper's): move the sample to a clearance of 0.2 mm by ascending the
clearance's gradient (cable_assembly_sim.pcia.clearance), find the closest waypoint of tau* (metric: mm, and the
plug's characteristic length x rad), and test the straight motion to the waypoint 5 % of tau* further on. The mode is
adverse when more than 25 % of its samples are blocked.

Recovery (the straight insertion's analogue of the paper's planned recovery trajectories): from a blocked sample,
lift along the socket axis until the clearance reaches `lift_clear`, then move straight onto tau* at that height
(aligned), then follow tau*. A sample is covered when every segment is clear; the resume progress is where it joins.

Mode graph: transitions between the modes of consecutive contact rows of the same episode in the sweeps, and from each
mode to the episode's end (seated or not): P(seated at the end | the mode was visited).

    ./run_usb.sh python scripts/pcia_usb_mode_class.py [--modes DIR]
    ./run_usb.sh python scripts/pcia_usb_mode_class.py --modes DIR --graph_only   (CPU: the mode graph only)
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from cable_assembly_sim.pcia.clearance import Clearance, so3_exp, so3_log

MODES = "/media/rp/Elements1/abhay_ws/cable-assembly/pcia/usb_sweeps/modes"
START_Z = 15.0
ELL = 12.0
"""The plug's characteristic length [mm] (its exposed shell): rotation [rad] x ELL = mm-eq, as the paper's l."""


def to_mm_eq(t, R):
    return torch.cat((t, ELL * so3_log(R)), -1)


@torch.no_grad()
def push_out(C, R, t, target=0.2, iters=80, step=0.05, eps=0.01):
    """Ascend the clearance's gradient until c >= target [mm] (finite differences in mm-eq)."""
    for _ in range(iters):
        c = C(R, t)
        need = c < target
        if not need.any():
            break
        g = torch.zeros(len(t), 6, device=t.device)
        for k in range(6):
            d = torch.zeros(6, device=t.device)
            d[k] = eps
            if k < 3:
                g[:, k] = (C(R, t + d[:3]) - C(R, t - d[:3])) / (2 * eps)
            else:
                Rp, Rm = so3_exp(d[3:] / ELL) @ R, so3_exp(-d[3:] / ELL) @ R
                g[:, k] = (C(Rp, t) - C(Rm, t)) / (2 * eps)
        gn = torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp_min(1e-6)
        mv = (g / gn) * ((target - c).clamp(0, step))[:, None] * 1.5
        mv = torch.where(need[:, None], mv, torch.zeros_like(mv))
        t = t + mv[:, :3]
        R = so3_exp(mv[:, 3:] / ELL) @ R
    return R, t, C(R, t)


@torch.no_grad()
def straight_clear(C, R0, t0, R1, t1, res=0.05, tol=-0.03):
    """Is the straight motion (translation linear, rotation geodesic) from (R0, t0) to (R1, t1) clear?"""
    w = so3_log(R1 @ R0.mT)
    L = torch.linalg.vector_norm(torch.cat((t1 - t0, ELL * w), -1), dim=-1)
    n = int(max(2, math.ceil(float(L.max()) / res) + 1))
    ok = torch.ones(len(t0), dtype=torch.bool, device=t0.device)
    for s in torch.linspace(0, 1, n, device=t0.device):
        ok &= C(so3_exp(w * s) @ R0, t0 + (t1 - t0) * s) > tol
    return ok


def waypoint(z):
    """The closest waypoint of tau* to a pose at height z: its progress (0 at START_Z, 1 seated)."""
    return (1.0 - z / START_Z).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=MODES)
    ap.add_argument("--members", type=int, default=400)
    ap.add_argument("--ahead", type=float, default=0.05)
    ap.add_argument("--adverse_above", type=float, default=0.25)
    ap.add_argument("--lift_clear", type=float, default=1.0, help="[mm] the recovery's lift ends at this clearance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0", help="torch device of the clearance field (cpu works: slower)")
    ap.add_argument("--graph_only", action="store_true",
                    help="CPU only: the mode graph and P(seated | visited), no geometric test -> mode_graph.json")
    a = ap.parse_args()
    t0 = time.time()
    if a.graph_only:
        z = np.load(os.path.join(a.modes, "modes.npz"))
        k = json.load(open(os.path.join(a.modes, "modes.json")))["k"]
        graph = mode_graph(z, k)
        json.dump(dict(params=vars(a), **graph), open(os.path.join(a.modes, "mode_graph.json"), "w"), indent=1)
        print(f"P(seated | visited) {graph['p_seated_given_visit']}, episodes {graph['episodes_visiting']} "
              f"({time.time() - t0:.0f} s) -> {a.modes}/mode_graph.json", flush=True)
        return
    dev = a.device
    torch.zeros(1, device=dev)  # CUDA before large host arrays (see pcia.clearance.Clearance)
    z = np.load(os.path.join(a.modes, "modes.npz"))
    info = json.load(open(os.path.join(a.modes, "modes.json")))
    lab, pose, k = z["labels"], z["pose"], info["k"]
    C = Clearance(dev, n_plug=3000, n_sock=3000)
    rng = np.random.default_rng(a.seed)
    res = []
    for m in range(k):
        mem = np.flatnonzero(lab == m)
        mem = mem if len(mem) <= a.members else rng.choice(mem, a.members, replace=False)
        P = torch.tensor(pose[mem], device=dev, dtype=torch.float32)
        R = so3_exp(torch.deg2rad(P[:, 3:]))
        t = P[:, :3]
        c_raw = C(R, t)
        R, t, c0 = push_out(C, R, t)
        p_close = waypoint(t[:, 2])
        p_tgt = (p_close + a.ahead).clamp(max=1.0)
        I = torch.eye(3, device=dev).expand(len(t), 3, 3)
        tgt = torch.stack((torch.zeros_like(p_tgt), torch.zeros_like(p_tgt), START_Z * (1 - p_tgt)), -1)
        go = straight_clear(C, R, t, I, tgt)
        blocked = ~go
        # Recovery: lift along +z until clear (or to the start height), then straight onto tau* there.
        Rl, tl = R.clone(), t.clone()
        lifted = torch.zeros_like(blocked)
        for _ in range(int(START_Z / 0.25)):
            c = C(Rl, tl)
            up = (c < a.lift_clear) & (tl[:, 2] < START_Z)
            if not up.any():
                break
            tl[:, 2] += 0.25 * up.float()
        lift_ok = straight_clear(C, R, t, Rl, tl)
        p_res = waypoint(tl[:, 2])
        join = torch.stack((torch.zeros_like(p_res), torch.zeros_like(p_res), START_Z * (1 - p_res)), -1)
        join_ok = straight_clear(C, Rl, tl, I, join)
        cover = lift_ok & join_ok
        bm = blocked.cpu().numpy()
        r = dict(mode=f"c{m}", share=info["modes"][m]["share"], tested=int(len(mem)),
                 clearance_raw_median_mm=float(c_raw.median()), pushed_out=float((c0 >= 0.19).float().mean()),
                 blocked=float(bm.mean()), adverse=bool(bm.mean() > a.adverse_above),
                 progress_median=float(p_close.median()),
                 recovery_covered=float(cover[blocked].float().mean()) if bm.any() else None,
                 recovery_lift_mm=float((tl[:, 2] - t[:, 2])[blocked].median()) if bm.any() else None,
                 recovery_resume_p=float(p_res[blocked].median()) if bm.any() else None)
        res.append(r)
        print(f"  c{m}: {r['share']:.1%}, blocked {r['blocked']:.0%} -> {'ADVERSE' if r['adverse'] else 'nominal'}; "
              f"progress {r['progress_median']:.2f}; raw clearance {r['clearance_raw_median_mm']:.3f} mm; "
              f"recovery covers {r['recovery_covered']}, lift {r['recovery_lift_mm']}, resume p {r['recovery_resume_p']} "
              f"({time.time() - t0:.0f} s)", flush=True)

    graph = mode_graph(z, k)
    out = dict(params=vars(a), ell_mm=ELL, start_z_mm=START_Z, modes=res, **graph)
    json.dump(out, open(os.path.join(a.modes, "mode_class.json"), "w"), indent=1)
    figure(a.modes, info, res, graph)
    print(f"done ({time.time() - t0:.0f} s) -> {a.modes}/mode_class.json", flush=True)


def mode_graph(z, k):
    """Transitions between consecutive contact rows' modes within an episode, and P(seated at the end | mode)."""
    files = [str(f) for f in z["files"]]
    idx, lab, src = z["idx"], z["labels"], z["src"]
    offs = np.cumsum([0] + [len(np.load(f)["rows"]) for f in files])
    T = np.zeros((k, k))
    visits, seat = np.zeros(k), np.zeros(k)
    for i, f in enumerate(files):
        d = np.load(f)
        cols = list(d["cols"])
        X = d["rows"]
        sel = src == i
        rows = idx[sel] - offs[i]
        w, e, t = (X[rows, cols.index(c)].astype(np.int64) for c in ("world", "ep", "t"))
        key = w * 100000 + e
        order = np.lexsort((t, key))
        kk, ll = key[order], lab[sel][order]
        same = kk[1:] == kk[:-1]
        np.add.at(T, (ll[:-1][same], ll[1:][same]), 1)
        ekey = d["ep_world"].astype(np.int64) * 100000 + d["ep_ep"].astype(np.int64)
        seated = dict(zip(ekey.tolist(), d["ep_seated_end"].tolist()))
        for kk_ in np.unique(kk):
            ms = np.unique(ll[kk == kk_])
            s_ = bool(seated.get(int(kk_), False))
            visits[ms] += 1
            seat[ms] += s_
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1)
    return dict(transitions=np.round(Tn, 4).tolist(), transition_counts=T.astype(int).tolist(),
                episodes_visiting=visits.astype(int).tolist(),
                p_seated_given_visit=np.round(seat / np.maximum(visits, 1), 3).tolist())


def figure(out, info, res, graph):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = info["k"]
    Tn = np.array(graph["transitions"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    off = Tn.copy()
    np.fill_diagonal(off, np.nan)
    im = axs[0].imshow(off, cmap="viridis")
    axs[0].set_xticks(range(k)), axs[0].set_yticks(range(k))
    lbl = [f"c{m}{'*' if r['adverse'] else ''}" for m, r in enumerate(res)]
    axs[0].set_xticklabels(lbl, fontsize=7, rotation=90), axs[0].set_yticklabels(lbl, fontsize=7)
    axs[0].set_xlabel("to mode"), axs[0].set_ylabel("from mode")
    axs[0].set_title("Mode graph: transition probability between consecutive\ncontact rows (self-transitions "
                     "hidden; * adverse)", fontsize=9)
    fig.colorbar(im, ax=axs[0], fraction=0.046)
    sh = np.array([r["share"] for r in res])
    ps = np.array(graph["p_seated_given_visit"])
    bl = np.array([r["blocked"] for r in res])
    col = ["tab:red" if r["adverse"] else "tab:blue" for r in res]
    axs[1].scatter(bl, ps, s=2000 * sh + 10, c=col, alpha=0.6)
    for m in range(k):
        axs[1].annotate(f"c{m}", (bl[m], ps[m]), fontsize=7, ha="center", va="center")
    axs[1].axvline(0.25, color="0.5", ls="--", lw=0.8)
    axs[1].set_xlabel("share of samples blocked from continuing (> 0.25: adverse)")
    axs[1].set_ylabel("P(seated at the end | mode visited)")
    axs[1].set_title("Geometric test vs outcome in the sweeps (size = share)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mode_class.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
