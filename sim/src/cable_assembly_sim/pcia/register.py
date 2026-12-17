"""Contact registration of the socket's pose for the cable-held USB-A insertion: idea 1 of the PCIA-CAD plan
(sim/docs/pcia_usb_report.md), in place of env.tap_localize's hand-written plate-edge fit.

Unknowns: the socket's pose X_s (robot frame) and the in-hand camera's constant bias D (the measured plug = the true
plug x D; in the env D is the grasp's knowledge error). An observation i is a measured plug pose T_i and whether the
plug was in contact (measured force above f_on) or free (below f_off); under (X_s, D) the true relative pose is
q_i = X_s^-1 T_i D^-1, and
    contact rows want  c(q_i) = 0       (the plug on the clearance field's zero set: touching the socket)
    free rows want     c(q_i) >= 0      (the plug not inside the socket)
with c the CAD clearance (pcia.clearance). The robot then drives the measured plug to X = X_s D (where it reads when
the true plug is seated). The paper's estimator registers against its manifold for X_s alone (its parts were bolted
to the flange); its limitations note that a gripped part's constant in-hand error can be estimated with it, since
both enter the relative pose. D's rotation is what makes that necessary here: a plug lying flat on a level face
reads as tilted by D, which no X_s alone explains. Its translation is mostly interchangeable with X_s's (a prior
settles it).

As the paper's estimator: multi-start guesses of X_s about the current estimate (the warm-start registration), each
refined (here by gradient descent on the field, as its distance-field refinement), and the guess of lowest residual
kept (one of its aggregation rules). Batched over episodes (E) x guesses (G) x observations (N) on the GPU.
"""

from __future__ import annotations

import math

import torch

from cable_assembly_sim.pcia.clearance import Clearance, so3_exp

ELL = 12.0
"""mm-eq per rad (the plug's length), for the optimiser's step and the bounds."""


class Registrar:
    def __init__(self, clearance: Clearance, guesses=24, iters=80, lr=(0.6, 0.02), bounds=(7.0, 7.0, 10.0, 7.0),
                 bias_bounds=(3.0, 3.0), estimate_bias=True, w_free=1.0, w_prior=0.02, trim=1.0, seed=0):
        """bounds: the socket's prior half-widths [mm x, y, z; deg]; bias_bounds: the in-hand bias's [mm; deg].
        lr: Adam's step [mm-eq] at the start and the end (cosine)."""
        dev = clearance.dev
        self.C, self.G, self.iters, self.lr = clearance, guesses, iters, lr
        r = math.radians
        self.b = torch.tensor(bounds[:3] + (r(bounds[3]),) * 3 + (bias_bounds[0],) * 3 + (r(bias_bounds[1]),) * 3,
                              device=dev)
        self.scale = torch.tensor([1.0] * 3 + [1.0 / ELL] * 3 + [1.0] * 3 + [1.0 / ELL] * 3, device=dev)
        self.bias = estimate_bias
        self.w_free, self.w_prior, self.trim = w_free, w_prior, trim
        self.gen = torch.Generator(device=dev).manual_seed(seed)

    def _poses(self, d, R0, t0):
        RX = so3_exp(d[..., 3:6]) @ R0[:, None]  # left perturbation of the prior, robot frame
        tX = t0[:, None] + d[..., 0:3]
        RD = so3_exp(d[..., 9:12])
        tD = d[..., 6:9]
        return RX, tX, RD, tD

    def _loss(self, d, R0, t0, Ri, ti, con, free):
        """d (E, G, 12): [X_s's perturbation of the prior (R0, t0) (E, ...); D] [mm, rad]; observations Ri
        (E, N, 3, 3), ti (E, N, 3) [mm]; masks con, free (E, N). -> (E, G) loss, (E, G) mean |c| over contacts."""
        E, G, _ = d.shape
        N = ti.shape[1]
        RX, tX, RD, tD = self._poses(d, R0, t0)
        RXt, RDt = RX.mT, RD.mT
        Rm = Ri[:, None] @ RDt[:, :, None]  # (E, G, N, 3, 3): the true plug, robot frame
        tm = ti[:, None] - (Rm @ tD[:, :, None, :, None])[..., 0]
        Rq = RXt[:, :, None] @ Rm
        tq = (RXt[:, :, None] @ (tm - tX[:, :, None])[..., None])[..., 0]
        c = self.C(Rq.reshape(-1, 3, 3), tq.reshape(-1, 3), chunk=4096).reshape(E, G, N)
        cm, fm = con[:, None].float(), free[:, None].float()
        if self.trim < 1.0:
            # Trimmed: the best `trim` share of the contact rows. A row read as contact in free air (sensor noise and
            # bias near the threshold) sits millimetres off the surface and would pull the fit to a wrong pose.
            n = cm.sum(-1)
            k = (n * self.trim).ceil().clamp_min(1)
            v = torch.where(cm > 0, c.abs(), torch.full_like(c, float("inf"))).sort(-1).values
            keep = (torch.arange(N, device=c.device) < k[..., None]) & torch.isfinite(v)
            e_con = torch.where(keep, v, torch.zeros_like(v)).sum(-1) / k
        else:
            e_con = (c.abs() * cm).sum(-1) / cm.sum(-1).clamp_min(1)
        e_free = ((-c).clamp_min(0) * fm).sum(-1) / fm.sum(-1).clamp_min(1)
        prior = ((d / self.b) ** 2).sum(-1)
        return e_con + self.w_free * e_free + self.w_prior * prior, e_con

    def fit(self, R0, t0, Ri, ti, con, free):
        """Prior socket (R0 (E, 3, 3), t0 (E, 3) [mm]); observations as _loss. -> the measured plug's target
        X = X_s D (R (E, 3, 3), t (E, 3)), loss (E,), contact residual (E,) [mm], every guess's loss (E, G)."""
        E, dev = len(t0), t0.device
        bu = self.b / self.scale  # mm-eq: Adam steps ~lr in every coordinate
        u = torch.zeros(E, self.G, 12, device=dev)
        u[..., :6] = (torch.rand(E, self.G, 6, device=dev, generator=self.gen) * 2 - 1) * bu[:6]
        u[:, 0] = 0.0  # the prior itself
        u.requires_grad_(True)
        opt = torch.optim.Adam([u], lr=self.lr[0])
        mask = torch.ones(12, device=dev)
        if not self.bias:
            mask[6:] = 0.0
        for k in range(self.iters):
            lr = self.lr[1] + 0.5 * (self.lr[0] - self.lr[1]) * (1 + math.cos(math.pi * k / self.iters))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad()
            with torch.enable_grad():
                loss, _ = self._loss(u * self.scale * mask, R0, t0, Ri, ti, con, free)
                loss.sum().backward()
            opt.step()
            with torch.no_grad():
                u.data = torch.maximum(torch.minimum(u.data, bu * 1.5), -bu * 1.5) * mask
        with torch.no_grad():
            d = u * self.scale * mask
            loss, e_con = self._loss(d, R0, t0, Ri, ti, con, free)
            best = loss.argmin(1)
            i = torch.arange(E, device=dev)
            RX, tX, RD, tD = self._poses(d[i, best][:, None], R0, t0)
            RX, tX, RD, tD = RX[:, 0], tX[:, 0], RD[:, 0], tD[:, 0]
            R = RX @ RD
            t = tX + (RX @ tD[..., None])[..., 0]
            return R, t, loss[i, best], e_con[i, best], loss
