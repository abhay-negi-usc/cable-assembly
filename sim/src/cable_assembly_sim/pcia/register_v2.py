"""DRAFT, NEVER RUN (agent stopped 2026-12-16 before its smoke test; see docs/pcia_cable_handoff.md item 4).

Contact registration, v2 (workstream "registration-v2", docs/pcia_notes/registration_v2.md): the same model as
pcia.register.Registrar (the socket X_s and the in-hand camera's bias D against the CAD clearance; contact rows want
c = 0, free rows c >= 0; the robot drives the measured plug to X = X_s D), with the fixes found offline:

1. **The bias D as the env makes it (4 DOF, its true range).** D is the grasp's knowledge error carried to the plug:
   t_D = (0, g_y + L rot, g_z), rotation vector (rot, 0, roll), L = 88.1 mm (the grasp-to-plug lever; fitted on the
   sweeps' episode tables, residual < 0.1 mm), with g_y, g_z in +-3 mm and rot, roll in +-3 deg. v1 gave D six free
   DOF bounded at 3 mm / 3 deg (clamped at 1.5x): the true D_y reaches 7.5 mm (p90 5.2), so the truth sat outside or
   at the edge of v1's search box and its quadratic prior charged it ~0.05 mm of loss -- the whole "the truth scores
   worse" gap of the v1 diagnosis.
2. **The prior as the env draws it: uniform in a box** (socket +-7 mm, +-7 mm, +-10 mm, +-7 deg; grasp as above).
   Guesses and iterates are clamped to the box (v1: 1.5x the bounds, plus a quadratic pull to the centre that biases
   every estimate toward the prior). `prior="quad"` keeps v1's behaviour for comparison.
3. **Candidates, not a pick.** `fit_candidates` returns every guess's converged parameters and loss; `aggregate` turns
   them into an estimate: the min-loss guess (v1), or a posterior over the guesses (weights exp(-(L - L_min) / T)),
   clustered by where each puts the plug's tip, reporting the weighted mean of the heaviest cluster, with gates
   (fall back toward the prior when the posterior is spread or the move is not supported by the data).
4. **Rescoring on more rows.** The gradient steps use a subsample (~96 rows); `score` evaluates candidates on a
   larger row set without gradients, so the pick among near-equal candidates uses all the evidence.

Shapes as v1: episodes E, guesses G, observations N; lengths in mm, angles in rad.
"""

from __future__ import annotations

import math

import torch

from cable_assembly_sim.pcia.clearance import Clearance, so3_exp

ELL = 12.0
"""mm-eq per rad of the socket's rotation (the plug's length), for the optimiser's step."""
LEVER = 88.1
"""[mm] D_y per rad of the grasp's rotation about the jaws' closing axis (the grasp-to-plug lever)."""
TIP = (0.0, 0.0, -4.837)
"""The plug's tip centre in the plug frame [mm]."""


def bias_map(kind, dev):
    """The linear map from the bias parameters to D's 6-vector (t_D [mm], rotation vector [rad]), and their bounds
    [mm / rad] and optimiser scales (mm-eq per unit)."""
    r = math.radians
    if kind == "grasp":
        M = torch.zeros(6, 4, device=dev)
        M[1, 0], M[2, 1] = 1.0, 1.0  # g_y, g_z
        M[1, 2], M[3, 2] = LEVER, 1.0  # rot: D_y += L rot, rotation about plug x
        M[5, 3] = 1.0  # roll about plug z
        b = torch.tensor([3.0, 3.0, r(3.0), r(3.0)], device=dev)
        s = torch.tensor([1.0, 1.0, 1.0 / LEVER, 1.0 / ELL], device=dev)
    elif kind == "free6":  # v1's
        M = torch.eye(6, device=dev)
        b = torch.tensor([3.0] * 3 + [r(3.0)] * 3, device=dev)
        s = torch.tensor([1.0] * 3 + [1.0 / ELL] * 3, device=dev)
    elif kind == "none":
        M = torch.zeros(6, 0, device=dev)
        b = torch.zeros(0, device=dev)
        s = torch.zeros(0, device=dev)
    else:
        raise ValueError(kind)
    return M, b, s


class RegistrarV2:
    def __init__(self, clearance: Clearance, guesses=32, iters=80, lr=(0.6, 0.02), bounds=(7.0, 7.0, 10.0, 7.0),
                 bias="grasp", prior="box", w_prior=0.02, clamp=1.0, w_free=1.0, bias_init="zero",
                 agg="mode", temp=0.01, radius=1.0, gate=None, seed=0, device=None):
        """bounds: the socket's prior half-widths [mm x, y, z; deg]. prior "box": uniform in the bounds (iterates
        clamped to `clamp` x the bounds, no pull); "quad": v1's w_prior * sum((theta / b)^2). bias: "grasp" (4 DOF,
        the env's), "free6" (v1's), "none". agg / temp / radius / gate: the defaults of `aggregate` used by `fit`.
        clearance None (with `device`): only the pose maths and `aggregate` (offline analysis on saved candidates)."""
        dev = clearance.dev if clearance is not None else device
        self.C, self.G, self.iters, self.lr = clearance, guesses, iters, lr
        r = math.radians
        Mb, bb, sb = bias_map(bias, dev)
        self.P = 6 + Mb.shape[1]
        self.M = torch.zeros(12, self.P, device=dev)  # theta -> d (12) = [socket dt, w; D's t, w]
        self.M[:6, :6] = torch.eye(6, device=dev)
        self.M[6:, 6:] = Mb
        self.b = torch.cat((torch.tensor(bounds[:3] + (r(bounds[3]),) * 3, device=dev), bb))
        self.scale = torch.cat((torch.tensor([1.0] * 3 + [1.0 / ELL] * 3, device=dev), sb))
        self.bias, self.prior, self.w_prior, self.clamp, self.w_free = bias, prior, w_prior, clamp, w_free
        self.bias_init = bias_init
        self.agg = dict(rule=agg, temp=temp, radius=radius, gate=gate)
        self.tip = torch.tensor(TIP, device=dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed)

    # ---- the model ----------------------------------------------------------------------------------------------

    def poses(self, th, R0, t0):
        """theta (E, G, P) -> X_s (RX, tX) and D (RD, tD), each (E, G, ...)."""
        d = th @ self.M.T
        RX = so3_exp(d[..., 3:6]) @ R0[:, None]  # left perturbation of the prior, robot frame
        tX = t0[:, None] + d[..., 0:3]
        return RX, tX, so3_exp(d[..., 9:12]), d[..., 6:9]

    def target(self, th, R0, t0):
        """The measured plug's target X = X_s D, (E, G, 3, 3), (E, G, 3)."""
        RX, tX, RD, tD = self.poses(th, R0, t0)
        return RX @ RD, tX + (RX @ tD[..., None])[..., 0]

    def tip_of(self, th, R0, t0):
        """Where the measured plug's tip goes at the target, robot frame (E, G, 3)."""
        R, t = self.target(th, R0, t0)
        return (R @ self.tip)[..., :] + t

    def clearances(self, th, R0, t0, Ri, ti, chunk=4096):
        """c of every observation under every guess (E, G, N) [mm]."""
        E, G, _ = th.shape
        N = ti.shape[1]
        RX, tX, RD, tD = self.poses(th, R0, t0)
        Rm = Ri[:, None] @ RD.mT[:, :, None]  # (E, G, N, 3, 3): the true plug, robot frame
        tm = ti[:, None] - (Rm @ tD[:, :, None, :, None])[..., 0]
        RXt = RX.mT
        Rq = RXt[:, :, None] @ Rm
        tq = (RXt[:, :, None] @ (tm - tX[:, :, None])[..., None])[..., 0]
        return self.C(Rq.reshape(-1, 3, 3), tq.reshape(-1, 3), chunk=chunk).reshape(E, G, N)

    def prior_term(self, th):
        u = th / self.b
        if self.prior == "quad":
            return self.w_prior * (u ** 2).sum(-1)
        return self.w_prior * ((u.abs() - 1.0).clamp_min(0) ** 2).sum(-1)  # box: zero inside

    def loss(self, th, R0, t0, Ri, ti, con, free, wc=None, wf=None):
        """-> total (E, G), e_con (E, G), e_free (E, G). wc / wf: optional per-row weights (E, N)."""
        c = self.clearances(th, R0, t0, Ri, ti)
        cm = con.float() if wc is None else con.float() * wc
        fm = free.float() if wf is None else free.float() * wf
        cm, fm = cm[:, None], fm[:, None]
        e_con = (c.abs() * cm).sum(-1) / cm.sum(-1).clamp_min(1e-6)
        e_free = ((-c).clamp_min(0) * fm).sum(-1) / fm.sum(-1).clamp_min(1e-6)
        return e_con + self.w_free * e_free + self.prior_term(th), e_con, e_free

    # ---- the search ---------------------------------------------------------------------------------------------

    def guesses(self, E, dev):
        bu = self.b / self.scale
        u = torch.zeros(E, self.G, self.P, device=dev)
        u[..., :6] = (torch.rand(E, self.G, 6, device=dev, generator=self.gen) * 2 - 1) * bu[:6]
        if self.bias_init == "random" and self.P > 6:
            u[..., 6:] = (torch.rand(E, self.G, self.P - 6, device=dev, generator=self.gen) * 2 - 1) * bu[6:]
        u[:, 0] = 0.0  # the prior itself
        return u * self.scale

    def refine(self, th, R0, t0, Ri, ti, con, free, iters=None, lr=None, wc=None, wf=None):
        """Adam on the loss from theta (E, G, P); iterates clamped to `clamp` x the bounds."""
        iters = self.iters if iters is None else iters
        lr = self.lr if lr is None else lr
        bu = self.b / self.scale * self.clamp
        u = (th / self.scale).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr[0])
        for k in range(iters):
            for g in opt.param_groups:
                g["lr"] = lr[1] + 0.5 * (lr[0] - lr[1]) * (1 + math.cos(math.pi * k / iters))
            opt.zero_grad()
            with torch.enable_grad():
                L, _, _ = self.loss(u * self.scale, R0, t0, Ri, ti, con, free, wc, wf)
                L.sum().backward()
            opt.step()
            with torch.no_grad():
                u.data = torch.maximum(torch.minimum(u.data, bu), -bu)
        return (u * self.scale).detach()

    @torch.no_grad()
    def score(self, th, R0, t0, Ri, ti, con, free, wc=None, wf=None):
        return self.loss(th, R0, t0, Ri, ti, con, free, wc, wf)

    def fit_candidates(self, R0, t0, Ri, ti, con, free, wc=None, wf=None):
        """-> dict: theta (E, G, P), loss / e_con / e_free (E, G), tip (E, G, 3)."""
        th = self.refine(self.guesses(len(t0), t0.device), R0, t0, Ri, ti, con, free, wc=wc, wf=wf)
        L, ec, ef = self.score(th, R0, t0, Ri, ti, con, free, wc, wf)
        return dict(theta=th, loss=L, e_con=ec, e_free=ef, tip=self.tip_of(th, R0, t0).detach())

    # ---- the estimate -------------------------------------------------------------------------------------------

    @torch.no_grad()
    def aggregate(self, th, loss, tip, R0, t0, rule="mode", temp=0.01, radius=1.0, gate=None):
        """Candidates -> one theta per episode (E, P) and diagnostics.
        rule: "min" (v1), "mean" (posterior mean of all guesses), "mode" (posterior mean of the heaviest cluster;
        clusters: greedy by loss, guesses whose tip lies within `radius` mm laterally of a seed's).
        Weights w = exp(-(L - L_min) / temp). gate: None, or a dict with
            "mass": the heaviest cluster's share below which the lateral estimate falls back (to "to");
            "support": the loss margin [mm] the best guess must beat the best guess near the prior by (within
                       `radius` mm of the prior's tip) for a lateral move to be taken;
            "to": "prior" (the prior's lateral position; the registered height and tilt kept), "mean" (the
                  posterior mean's).
        Returns theta (E, P) and a dict (mass, spread [mm], n_eff, gated (E,) bool, lateral shift applied)."""
        E, G, P = th.shape
        dev = th.device
        Lmin = loss.min(1, keepdim=True).values
        w = torch.exp(-(loss - Lmin) / max(temp, 1e-9))
        w = w / w.sum(1, keepdim=True)
        # The tip in the prior's frame (what the robot knows); lateral = its x, y.
        q = (R0.mT[:, None] @ (tip - t0[:, None])[..., None])[..., 0]
        xy = q[..., :2]
        mean_xy = (w[..., None] * xy).sum(1)
        spread = ((w * ((xy - mean_xy[:, None]) ** 2).sum(-1)).sum(1)).sqrt()
        n_eff = 1.0 / (w ** 2).sum(1)
        i = torch.arange(E, device=dev)
        if rule == "min":
            best = loss.argmin(1)
            out = th[i, best]
            mass = w[i, best]
            sel = torch.zeros(E, G, dtype=torch.bool, device=dev)
            sel[i, best] = True
        elif rule == "mean":
            out = (w[..., None] * th).sum(1)
            mass = torch.ones(E, device=dev)
            sel = torch.ones(E, G, dtype=torch.bool, device=dev)
        else:
            lab = torch.full((E, G), -1, dtype=torch.long, device=dev)
            order = loss.argsort(1)
            dist = torch.linalg.vector_norm(xy[:, :, None] - xy[:, None], dim=-1)  # (E, G, G)
            for k in range(G):  # greedy: the best unlabelled guess seeds a cluster of the unlabelled within radius
                s = order[:, k]
                free_s = lab[i, s] < 0
                near = (dist[i, s] < radius) & (lab < 0) & free_s[:, None]
                lab = torch.where(near, torch.full_like(lab, k), lab)
            cm = torch.zeros(E, G, device=dev).scatter_add_(1, lab.clamp_min(0), w)  # mass per cluster id
            top = cm.argmax(1)
            sel = lab == top[:, None]
            ws = w * sel
            mass = ws.sum(1)
            out = (ws[..., None] * th).sum(1) / mass[:, None].clamp_min(1e-12)
        diag = dict(mass=mass, spread=spread, n_eff=n_eff, gated=torch.zeros(E, dtype=torch.bool, device=dev))
        if gate:
            gated = torch.zeros(E, dtype=torch.bool, device=dev)
            if gate.get("mass") is not None:
                gated |= mass < gate["mass"]
            if gate.get("spread") is not None:
                gated |= spread > gate["spread"]
            if gate.get("support") is not None:
                near0 = torch.linalg.vector_norm(xy - self.tip_prior_xy(R0, t0)[:, None], dim=-1) < radius
                L_near = torch.where(near0, loss, torch.full_like(loss, float("inf"))).min(1).values
                gated |= (L_near - Lmin[:, 0]) < gate["support"]
            to = gate.get("to", "prior")
            if gated.any():
                # Keep the estimate's height and tilt; move its tip laterally (the prior's frame) to the fallback.
                cur = self.tip_of(out[:, None], R0, t0)[:, 0]
                cur_xy = (R0.mT @ (cur - t0)[..., None])[..., 0][:, :2]
                goal = self.tip_prior_xy(R0, t0) if to == "prior" else mean_xy
                shift = torch.zeros(E, 3, device=dev)
                shift[:, :2] = goal - cur_xy
                shift = (R0 @ shift[..., None])[..., 0]  # robot frame
                out = out.clone()
                out[gated, 0:3] = out[gated, 0:3] + shift[gated]  # a socket translation moves X's tip by the same
            diag["gated"] = gated
        return out, diag

    def tip_prior_xy(self, R0, t0):
        """The prior's tip, laterally in the prior's frame: the measured plug at X = X_obs puts it at TIP (0, 0)."""
        return self.tip[None, :2].expand(len(t0), 2)

    # ---- drop-in for Registrar.fit ------------------------------------------------------------------------------

    def fit(self, R0, t0, Ri, ti, con, free, rescore=None):
        """As Registrar.fit: -> the measured plug's target X (R (E, 3, 3), t (E, 3)), the chosen guess's loss (E,), its
        contact residual (E,), every guess's loss (E, G). rescore: optional (Ri, ti, con, free) on more rows, used
        for the weights."""
        c = self.fit_candidates(R0, t0, Ri, ti, con, free)
        L, ec = c["loss"], c["e_con"]
        if rescore is not None:
            L, ec, _ = self.score(c["theta"], R0, t0, *rescore)
        th, diag = self.aggregate(c["theta"], L, c["tip"], R0, t0, **self.agg)
        self.last = dict(candidates=c, diag=diag)
        R, t = self.target(th[:, None], R0, t0)
        with torch.no_grad():
            Lb, ecb, _ = self.score(th[:, None], R0, t0, Ri, ti, con, free)
        return R[:, 0], t[:, 0], Lb[:, 0], ecb[:, 0], L
