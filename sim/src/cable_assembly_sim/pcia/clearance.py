"""The clearance c(T) of the USB-A plug at a pose T in the socket frame: the signed distance between the plug and the
receptacle + panel [mm] (> 0 apart, < 0 overlapping), as the RCIM paper's planner and mode classifier use it (Sec.
5.2, "Clearance"): a signed distance field of the fixed part evaluated at points sampled on the held part. Here
also the reverse (points on the receptacle near its opening, in the plug's field), so a thin feature (the tongue, the
0.3 mm walls round the plug's tongue cavity) cannot pass between samples.

Fields are grids of the meshes' signed distance (Warp winding-number queries), built once and cached: the socket
at 0.04 mm round the opening and 0.2 mm out to +-24 mm; the plug at 0.04 mm. Lookups are trilinear (torch
grid_sample), batched over poses, differentiable in the points.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import warp as wp

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cable_assembly_sim" / "pcia"
FINE = ((-8.0, 8.0), (-6.0, 6.5), (-6.0, 7.2), 0.04)
"""The socket's fine grid [mm]: round the opening, its lead-in and the face's inner part."""
COARSE = ((-24.0, 24.0), (-24.0, 24.0), (-6.0, 12.0), 0.2)
PLUG = ((-6.6, 6.6), (-2.4, 3.3), (-5.4, 7.8), 0.04)


@wp.kernel
def _sdf_kernel(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, pts[i], 1.0e3, 2.0, 0.5)
    d = float(1.0e3)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        d = wp.length(pts[i] - c) * q.sign
    out[i] = d


def _grid_sdf(meshes, box, device):
    (x0, x1), (y0, y1), (z0, z1), h = box
    xs, ys, zs = (np.arange(a, b + 1e-9, h, dtype=np.float32) for a, b in ((x0, x1), (y0, y1), (z0, z1)))
    G = np.full((len(zs), len(ys), len(xs)), 1e3, np.float32)  # (D, H, W) = (z, y, x)
    X, Y = np.meshgrid(xs, ys, indexing="xy")  # (H, W)
    for m in meshes:
        for k, z in enumerate(zs):
            pts = np.stack((X.ravel(), Y.ravel(), np.full(X.size, z, np.float32)), -1)
            p = wp.array(pts, dtype=wp.vec3, device=device)
            o = wp.zeros(len(pts), dtype=float, device=device)
            wp.launch(_sdf_kernel, dim=len(pts), inputs=[m.id, p], outputs=[o], device=device)
            G[k] = np.minimum(G[k], o.numpy().reshape(X.shape))
    return G, np.array([x0, y0, z0, h], np.float32), np.array(G.shape, np.int64)


def _surface_points(v, f, n, rng, keep=None):
    import trimesh

    m = trimesh.Trimesh(v, f.reshape(-1, 3), process=False)
    pts, _ = trimesh.sample.sample_surface_even(m, n * 3, seed=int(rng.integers(1 << 30)))
    if keep is not None:
        pts = pts[keep(pts)]
    if len(pts) > n:
        pts = pts[rng.choice(len(pts), n, replace=False)]
    return pts.astype(np.float32)


def build_fields(path=CACHE / "usb_fields.npz", device="cuda:0"):
    """Build (or load) the grids and the sample points, in mm."""
    path = Path(path)
    if path.exists():
        return dict(np.load(path))
    from cable_assembly_sim.newton_usb.model import PLUG_USD, SOCKET_USD, _read_meshes, panel_mesh

    pv, pf = _read_meshes(PLUG_USD, ("plug",))["plug"]
    sv, sf = _read_meshes(SOCKET_USD, ("receptacle",))["receptacle"]
    nv, nf = panel_mesh()
    mk = lambda v, f: wp.Mesh(wp.array(v * 1e3, dtype=wp.vec3, device=device),  # noqa: E731
                              wp.array(np.asarray(f, np.int32).ravel(), dtype=wp.int32, device=device))
    m_plug, m_sock, m_panel = mk(pv, pf), mk(sv, sf), mk(nv, nf)
    out = {}
    for name, meshes, box in (("fine", (m_sock, m_panel), FINE), ("coarse", (m_sock, m_panel), COARSE),
                              ("plug", (m_plug,), PLUG)):
        G, o, s = _grid_sdf(meshes, box, device)
        out[f"{name}_grid"], out[f"{name}_origin"], out[f"{name}_shape"] = G, o, s
    rng = np.random.default_rng(0)
    out["plug_pts"] = _surface_points(pv * 1e3, np.asarray(pf), 6000, rng)
    near = lambda p: (np.abs(p[:, 0]) < 8.0) & (np.abs(p[:, 1]) < 6.0) & (p[:, 2] > -5.6)  # noqa: E731
    out["sock_pts"] = _surface_points(sv * 1e3, np.asarray(sf), 6000, rng, keep=near)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


class Clearance:
    """c(R, p): R (B, 3, 3), p (B, 3) [mm], the plug in the socket frame -> (B,) [mm]. `n_plug` / `n_sock` subsample
    the points (fewer: faster, coarser)."""

    def __init__(self, device="cuda:0", n_plug=6000, n_sock=6000, fields=None):
        # Initialise CUDA before the ~200 MB of grids reach host memory: with the workstation's swap full, a large
        # host allocation before the driver's first initialisation made cuInit fail ("CUDA driver initialization
        # failed", error 3) -- every time, on 2026-12-16.
        torch.zeros(1, device=device)
        f = fields or build_fields(device=device)
        self.dev = device
        t = lambda k: torch.tensor(f[k], device=device)  # noqa: E731
        self.grids = {k: (t(f"{k}_grid")[None, None], t(f"{k}_origin"), t(f"{k}_shape")) for k in ("fine", "coarse", "plug")}
        g = torch.Generator().manual_seed(0)
        pp, sp = torch.tensor(f["plug_pts"]), torch.tensor(f["sock_pts"])
        self.plug_pts = pp[torch.randperm(len(pp), generator=g)[:n_plug]].to(device)
        self.sock_pts = sp[torch.randperm(len(sp), generator=g)[:n_sock]].to(device)

    def _lookup(self, key, x):
        """x (..., 3) [mm] -> the grid's signed distance; outside its box, the value at the nearest point of the box
        plus the distance to it (an upper bound: such points are far from contact)."""
        G, o, s = self.grids[key]
        ext = (s.flip(0) - 1).float() * o[3]  # (x, y, z) extents
        xc = torch.minimum(torch.maximum(x, o[:3]), o[:3] + ext)
        u = (xc - o[:3]) / ext * 2.0 - 1.0
        v = Fn.grid_sample(G, u.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True)
        return v.reshape(x.shape[:-1]) + torch.linalg.vector_norm(x - xc, dim=-1)

    def socket_sdf(self, x):
        (x0, x1), (y0, y1), (z0, z1), _ = FINE
        inside = (x[..., 0] > x0) & (x[..., 0] < x1) & (x[..., 1] > y0) & (x[..., 1] < y1) & (x[..., 2] > z0) & (x[..., 2] < z1)
        return torch.where(inside, self._lookup("fine", x), self._lookup("coarse", x))

    def __call__(self, R, p, chunk=256):
        if torch.is_grad_enabled() and (R.requires_grad or p.requires_grad):
            return self._with_grad(R, p, chunk)
        outs = []
        for i in range(0, len(R), chunk):
            Ri, pi = R[i:i + chunk], p[i:i + chunk]
            a = self.socket_sdf(torch.einsum("bij,nj->bni", Ri, self.plug_pts) + pi[:, None])
            b = self._lookup("plug", torch.einsum("bji,bnj->bni", Ri, self.sock_pts[None] - pi[:, None]))
            outs.append(torch.minimum(a.min(1).values, b.min(1).values))
        return torch.cat(outs)

    def _with_grad(self, R, p, chunk):
        """c is a min over points: its (sub)gradient flows through the minimising point only. Find it without
        autograd, then evaluate just that point with it (memory: one point per pose, not thousands)."""
        with torch.no_grad():
            ia, ib, use_a = [], [], []
            for i in range(0, len(R), chunk):
                Ri, pi = R[i:i + chunk].detach(), p[i:i + chunk].detach()
                a = self.socket_sdf(torch.einsum("bij,nj->bni", Ri, self.plug_pts) + pi[:, None])
                b = self._lookup("plug", torch.einsum("bji,bnj->bni", Ri, self.sock_pts[None] - pi[:, None]))
                va, ja = a.min(1)
                vb, jb = b.min(1)
                ia.append(ja), ib.append(jb), use_a.append(va <= vb)
            ia, ib, use_a = torch.cat(ia), torch.cat(ib), torch.cat(use_a)
        xa = (R @ self.plug_pts[ia][..., None])[..., 0] + p
        xb = (R.mT @ (self.sock_pts[ib] - p)[..., None])[..., 0]
        return torch.where(use_a, self.socket_sdf(xa), self._lookup("plug", xb))


def so3_exp(w):
    """w (..., 3) [rad] -> (..., 3, 3)."""
    th = torch.linalg.vector_norm(w, dim=-1, keepdim=True).clamp_min(1e-12)
    k = w / th
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=w.device, dtype=w.dtype) + s * K + (1 - c) * K @ K


def so3_log(R):
    """(..., 3, 3) -> (..., 3) [rad] (angles below pi)."""
    tr = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp(-1.0, 3.0)
    th = torch.arccos(((tr - 1) / 2).clamp(-1.0, 1.0))
    v = torch.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    s = torch.sin(th)
    scale = torch.where(s > 1e-6, th / (2 * s.clamp_min(1e-12)), torch.full_like(th, 0.5))
    return v * scale[..., None]
