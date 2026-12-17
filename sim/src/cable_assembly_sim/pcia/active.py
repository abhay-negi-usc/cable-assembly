"""Active tapping for the cable-held USB-A insertion: a particle filter over the socket's pose, updated by taps, each
tap placed where the particles disagree most (the plan's idea 5; docs/pcia_notes/active_tapping.md).

State X: where the MEASURED plug is when the true plug is seated (the socket's pose x the in-hand camera's bias D),
as in pcia.register; robot (world) frame, mm.

A tap: the plug lowered vertically (world -z) until the measured contact force passes a threshold. Observation: the
measured plug origin's world height at the touch (its xy and orientation measured too). Prediction under X, from
the socket's TOP-SURFACE heightmap H(u, v) (socket frame: the highest point of receptacle + panel above (u, v)):
the plug's tip-region points p_j (at the tap's xy and orientation, origin at height 0) moved into X's frame give
    z_pred = max_j ( H(p_j,u, p_j,v) - p_j,z )
the lift of the plug's origin at which its first point touches (small-tilt approximation: the descent taken along
the socket's z). Over the opening, H is its floor (or the tongue), so a plug that fits sinks; one that straddles the
shell's rim touches the rim.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from cable_assembly_sim.pcia.clearance import build_fields, so3_exp, so3_log

PANEL_TOP = 4.90
PANEL_R = 45.0
TIP_Z = -4.837
"""The plug's tip face in the plug frame [mm]."""


def top_surface(G, origin):
    """G (D, H, W) signed distance on a (z, y, x) grid, origin (x0, y0, z0, h) -> (H, W) height of the highest solid
    point of each column [mm] (-20 where the column is empty), with the zero crossing interpolated."""
    D = G.shape[0]
    x0, y0, z0, h = origin
    solid = G <= 0
    has = solid.any(0)
    k = D - 1 - np.argmax(solid[::-1], axis=0)  # the topmost solid index
    k = np.where(has, k, 0)
    g0 = np.take_along_axis(G, k[None], 0)[0]
    g1 = np.take_along_axis(G, np.minimum(k + 1, D - 1)[None], 0)[0]
    frac = np.where((g1 > g0) & (k + 1 < D), -g0 / np.maximum(g1 - g0, 1e-9), 0.0)
    Hm = z0 + (k + np.clip(frac, 0.0, 1.0)) * h
    return np.where(has, Hm, -20.0).astype(np.float32)


class HeightMap:
    """H(u, v) of receptacle + panel [mm], socket frame: a fine map round the opening, a coarse one to +-24 mm, the
    panel's top beyond (to its 45 mm edge)."""

    def __init__(self, device="cuda:0", fields=None):
        torch.zeros(1, device=device)  # CUDA before the grids reach host memory (see pcia.clearance.Clearance)
        f = fields or build_fields(device=device)
        self.dev = device
        self.maps = {}
        for key in ("fine", "coarse"):
            Hm = top_surface(f[f"{key}_grid"], f[f"{key}_origin"])
            o = f[f"{key}_origin"]
            ext = np.array([(Hm.shape[1] - 1) * o[3], (Hm.shape[0] - 1) * o[3]], np.float32)
            self.maps[key] = (torch.tensor(Hm, device=device)[None, None], torch.tensor(o[:2], device=device),
                              torch.tensor(ext, device=device))
        self.plug_pts = torch.tensor(f["plug_pts"], device=device)

    def _look(self, key, uv):
        Hm, o, ext = self.maps[key]
        g = (uv - o) / ext * 2.0 - 1.0
        v = Fn.grid_sample(Hm, g.reshape(1, -1, 1, 2), mode="bilinear", padding_mode="border", align_corners=True)
        return v.reshape(uv.shape[:-1])

    def __call__(self, uv):
        """uv (..., 2) [mm] -> H (...)."""
        fo, fe = self.maps["fine"][1], self.maps["fine"][2]
        co, ce = self.maps["coarse"][1], self.maps["coarse"][2]
        in_f = ((uv >= fo) & (uv <= fo + fe)).all(-1)
        in_c = ((uv >= co) & (uv <= co + ce)).all(-1)
        out = torch.where(torch.linalg.vector_norm(uv, dim=-1) < PANEL_R, torch.full_like(uv[..., 0], PANEL_TOP),
                          torch.full_like(uv[..., 0], -20.0))
        return torch.where(in_f, self._look("fine", uv), torch.where(in_c, self._look("coarse", uv), out))

    def tip_points(self, n=160, band=1.2, seed=0):
        """The plug's points within `band` mm of its tip face (those that can touch first at tilts up to ~10 deg)."""
        p = self.plug_pts[self.plug_pts[:, 2] < TIP_Z + band]
        g = torch.Generator(device="cpu").manual_seed(seed)
        return p[torch.randperm(len(p), generator=g)[:n].to(p.device)]


class TapFilter:
    """Particle filters over X, one per world, batched. Particles are perturbations d (K, 6) [mm, rad] of the prior
    (R0, t0): R_X = exp(d_r) R0, t_X = t0 + d_t."""

    def __init__(self, hm: HeightMap, n_worlds, K=512, bounds=(10.0, 10.0, 12.0, 10.0), sigma=0.35,
                 jitter=(0.25, 0.1, 0.25), n_pts=96, seed=0):
        self.hm, self.K, self.sigma = hm, K, sigma
        dev = hm.dev
        self.dev = dev
        r = math.radians
        self.b = torch.tensor(bounds[:3] + (r(bounds[3]),) * 3, device=dev)
        self.jit = torch.tensor((jitter[0],) * 2 + (jitter[1],) + (r(jitter[2]),) * 3, device=dev)
        self.pts = hm.tip_points(n_pts, seed=seed)
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.R0 = torch.eye(3, device=dev).repeat(n_worlds, 1, 1)
        self.t0 = torch.zeros(n_worlds, 3, device=dev)
        self.d = torch.zeros(n_worlds, K, 6, device=dev)
        self.logw = torch.zeros(n_worlds, K, device=dev)

    def reset(self, ids, R0, t0):
        k = len(ids)
        self.R0[ids], self.t0[ids] = R0, t0
        self.d[ids] = (torch.rand(k, self.K, 6, device=self.dev, generator=self.gen) * 2 - 1) * self.b
        self.d[ids, 0] = 0.0
        self.logw[ids] = 0.0

    def poses(self, ids):
        d = self.d[ids]
        R = so3_exp(d[..., 3:]) @ self.R0[ids][:, None]
        t = self.t0[ids][:, None] + d[..., :3]
        return R, t  # (W, K, 3, 3), (W, K, 3)

    def predict(self, ids, xy, R_m, budget=2e7):
        """Predicted touch height [mm] of the plug's origin for taps at world xy (W, C, 2) with the plug's measured
        orientation R_m (W, 3, 3), under every particle: (W, C, K). `budget`: points per chunk (memory)."""
        R, t = self.poses(ids)
        P = torch.einsum("wij,nj->wni", R_m, self.pts)  # (W, N, 3): the plug's points about its origin, world
        chunk = max(1, int(budget // (len(ids) * self.K * len(self.pts))))
        out = []
        for c0 in range(0, xy.shape[1], chunk):
            q = xy[:, c0:c0 + chunk]  # (W, c, 2)
            Pw = P[:, None] + torch.cat((q, torch.zeros_like(q[..., :1])), -1)[:, :, None]  # (W, c, N, 3)
            # Into each particle's socket frame: R_X^T (p - t_X).
            Ps = torch.einsum("wkji,wcknj->wckni", R, Pw[:, :, None] - t[:, None, :, None, :])
            Hs = self.hm(Ps[..., :2])
            out.append((Hs - Ps[..., 2]).max(-1).values)
        return torch.cat(out, 1)

    # ---- the taps so far, per world --------------------------------------------------------------------------

    def _hist_init(self, n_worlds, T=16):
        dev = self.dev
        self.h_xy = torch.zeros(n_worlds, T, 2, device=dev)
        self.h_R = torch.eye(3, device=dev).repeat(n_worlds, T, 1, 1)
        self.h_z = torch.zeros(n_worlds, T, device=dev)
        self.h_n = torch.zeros(n_worlds, dtype=torch.long, device=dev)

    def _loglik(self, r, eps=0.05, span=20.0):
        """Robust log likelihood of residuals r [mm]: a Gaussian (sigma) mixed with a uniform outlier term (eps over
        `span` mm). Checked on 4000 recorded tap contacts at the true pose: residual median +0.02 mm, IQR +-0.25 mm,
        but 7% beyond 1 mm (panel and opening contacts), which a pure Gaussian would let collapse the particles."""
        g = (1 - eps) * torch.exp(-0.5 * (r / self.sigma) ** 2) / (math.sqrt(2 * math.pi) * self.sigma)
        return torch.log(g + eps / span)

    def _loglik_all(self, ids):
        """Log likelihood of every particle given all of its world's taps: (W, K)."""
        out = torch.zeros(len(ids), self.K, device=self.dev)
        n = self.h_n[ids]
        for t in range(int(n.max())):
            z = self.predict(ids, self.h_xy[ids, t][:, None], self.h_R[ids, t])[:, 0]
            out = out + torch.where((t < n)[:, None], self._loglik(self.h_z[ids, t][:, None] - z), torch.zeros_like(z))
        return out

    def update(self, ids, xy, R_m, z_obs, moves=2):
        """A tap's observation per world: xy (W, 2), R_m (W, 3, 3), z_obs (W,) [mm].
        The first tap SEEDS the particles: each one's height is set so that it predicts this touch (plus sigma noise),
        which takes the +-12 mm height prior out of the sampling (a uniform prior on height, a Gaussian likelihood:
        sampling height from the likelihood leaves the particles equally weighted). Later taps reweight; when the
        effective sample size falls under K/2, resample, then `moves` Metropolis steps on the likelihood of ALL taps
        (resample-move: the particles keep exploring instead of collapsing onto copies)."""
        if not hasattr(self, "h_n"):
            self._hist_init(len(self.R0))
        k = self.h_n[ids]
        self.h_xy[ids, k], self.h_R[ids, k], self.h_z[ids, k] = xy, R_m, z_obs
        self.h_n[ids] += 1
        first = k == 0
        if first.any():
            f = ids[first]
            z = self.predict(f, xy[first][:, None], R_m[first])[:, 0]
            self.d[f, :, 2] += (z_obs[first][:, None] - z) + torch.randn(z.shape, device=self.dev, generator=self.gen) * self.sigma
            self.logw[f] = 0.0
        later = ids[~first]
        if len(later):
            z = self.predict(later, xy[~first][:, None], R_m[~first])[:, 0]
            self.logw[later] += self._loglik(z_obs[~first][:, None] - z)
            self._resample_move(later, moves)

    def _resample_move(self, ids, moves):
        lw = self.logw[ids]
        w = torch.softmax(lw, -1)
        ess = 1.0 / (w ** 2).sum(-1)
        low = ess < self.K / 2
        self.logw[ids] = lw - lw.max(-1, keepdim=True).values
        if not low.any():
            return
        ii = ids[low]
        wl = w[low]
        u = (torch.rand(len(ii), 1, device=self.dev, generator=self.gen) + torch.arange(self.K, device=self.dev)) / self.K
        idx = torch.searchsorted(torch.cumsum(wl, -1).contiguous(), u.contiguous()).clamp(max=self.K - 1)
        self.d[ii] = torch.gather(self.d[ii], 1, idx[..., None].expand(-1, -1, 6))
        self.logw[ii] = 0.0
        ll = self._loglik_all(ii)
        for _ in range(moves):
            old = self.d[ii].clone()
            prop = old + torch.randn(old.shape, device=self.dev, generator=self.gen) * self.jit
            inside = ((prop[..., [0, 1, 3, 4, 5]].abs() <= self.b[[0, 1, 3, 4, 5]] * 1.5).all(-1))
            self.d[ii] = prop
            ll_new = self._loglik_all(ii)
            acc = inside & (torch.log(torch.rand(ll.shape, device=self.dev, generator=self.gen)) < ll_new - ll)
            self.d[ii] = torch.where(acc[..., None], prop, old)
            ll = torch.where(acc, ll_new, ll)

    def weights(self, ids):
        return torch.softmax(self.logw[ids], -1)

    def tips(self, ids):
        Rk, tk = self.poses(ids)
        return (Rk @ torch.tensor([0.0, 0.0, TIP_Z], device=self.dev)) + tk  # (W, K, 3)

    def estimate(self, ids, bw=0.7, radius=1.5):
        """The posterior's MODE (not its mean: a posterior split between plate-edge hypotheses has its mean between
        them): the particle of highest kernel density of the tip's xy (bandwidth bw mm), then the weighted mean of
        the particles within `radius` mm of it. -> (R (W, 3, 3), t (W, 3), lateral std, height std of that cluster [mm],
        the cluster's probability mass)."""
        w = self.weights(ids)
        tip = self.tips(ids)
        dens = []
        step = max(1, int(3e7 // (self.K * self.K)))
        for j in range(0, len(ids), step):  # batched over worlds, in chunks (K x K each)
            dd = torch.cdist(tip[j:j + step, :, :2], tip[j:j + step, :, :2])
            dens.append((torch.exp(-0.5 * (dd / bw) ** 2) * w[j:j + step, None]).sum(-1))
        dens = torch.cat(dens)
        i = torch.arange(len(ids), device=self.dev)
        mode = tip[i, dens.argmax(-1), :2]
        near = torch.linalg.vector_norm(tip[..., :2] - mode[:, None], dim=-1) < radius
        wc = w * near
        mass = wc.sum(-1)
        wc = wc / mass.clamp_min(1e-12)[:, None]
        d = (wc[..., None] * self.d[ids]).sum(1)
        R = so3_exp(d[:, 3:]) @ self.R0[ids]
        t = self.t0[ids] + d[:, :3]
        m = (wc[..., None] * tip).sum(1, keepdim=True)
        var = (wc[..., None] * (tip - m) ** 2).sum(1)
        return R, t, var[:, :2].sum(-1).sqrt(), var[:, 2].sqrt(), mass

    def select(self, ids, R_m, centre, half=8.0, n=7, fine_half=1.5, fine_n=5, avoid=None, min_sep=0.75, w_sink=4.0,
               here=None, cycle=15.0, speed=0.5):
        """The next tap's world xy per world. Candidates: a coarse n x n grid (+-half mm) and a fine one (+-fine_half)
        about `centre` (W, 2). Score: the weighted variance of the particles' predicted touch heights (where plate,
        panel, face and opening hypotheses disagree: information), plus w_sink x the probability that the plug sinks
        into the opening there (a Bayesian peck search: the tap that may simply succeed). avoid (W, M, 2): earlier
        taps (candidates within min_sep skipped). -> xy (W, 2), score (W,), the particles' predicted heights there
        (W, K)."""
        g = torch.linspace(-half, half, n, device=self.dev)
        gf = torch.linspace(-fine_half, fine_half, fine_n, device=self.dev)
        grid = torch.cat((torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2),
                          torch.stack(torch.meshgrid(gf, gf, indexing="ij"), -1).reshape(-1, 2)))
        xy = centre[:, None] + grid[None]  # (W, C, 2)
        z = self.predict(ids, xy, R_m)  # (W, C, K)
        _, t = self.poses(ids)
        face = t[..., 2] - TIP_Z + 6.2  # (W, K): the plug origin's height with its tip at the face
        sink = (z < face[:, None] - 1.5).float()
        zc = torch.maximum(z, z.max(-1, keepdim=True).values - 4.0)
        w = self.weights(ids)[:, None]
        m = (w * zc).sum(-1, keepdim=True)
        score = (w * (zc - m) ** 2).sum(-1) + w_sink * (w * sink).sum(-1)  # (W, C)
        if here is not None:
            # Information per step: a tap costs ~`cycle` steps plus the travel at `speed` mm a step (the env's 5 N
            # force cap holds the arm spring's stretch to ~0.5 mm, so the hand moves ~0.5 mm a step even in free air).
            dist = torch.linalg.vector_norm(xy - here[:, None], dim=-1)
            score = score / (cycle + dist / speed)
        if avoid is not None and avoid.shape[1]:
            near = (torch.cdist(xy, avoid) < min_sep).any(-1)
            score = torch.where(near, torch.full_like(score, -1.0), score)
        best = score.argmax(-1)
        i = torch.arange(len(ids), device=self.dev)
        return xy[i, best], score[i, best], z[i, best]
