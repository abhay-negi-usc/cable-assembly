"""The true contact wrench on the plug, per world, from the MuJoCo solver's constraint forces.

The env's `_wrench()` is the arm spring's force: what the hand applies, including the hand's own inertia while it
moves. The paper's simulated reference records the resultant of the contact forces on the held part instead, so
this reads the solver's contacts back (SolverMuJoCo.update_contacts into a Contacts that carries `force`) and sums,
per world, the forces of the plug's contacts with the receptacle and the panel. Newton stores each contact's force
as the force on shape0, at the contact's midpoint, in world coordinates; the torque part is torsional / rolling
friction, zero here (condim 3). The socket shapes are static, so their contact point is already in world.

Contacts of the cable's capsules with the adapter or the panel are summed separately (`cable_f`): they load the
hand through the cable but not the plug.
"""

from __future__ import annotations

import newton
import torch
import warp as wp


class PlugContactWrench:
    def __init__(self, env, held_bodies=None):
        """held_bodies: within-world body indices of the held part (e.g. the BNC's plug body and collar): its
        shapes count as the plug, every static shape as the socket. Default: the model's plug_shapes and
        socket_shapes (the USB envs)."""
        self.env = env
        um = getattr(env, "um", None) or env.bm
        self.spw = um.shapes_per_world
        nmax = int(env.solver.mjw_data.naconmax)
        self.contacts = newton.Contacts(nmax, 0, device=env.model.device, requested_attributes={"force"})
        dev = env.device
        kind = torch.full((self.spw,), 3, dtype=torch.long, device=dev)  # 3: other (the cable's capsules)
        if held_bodies is None:
            kind[torch.tensor(um.plug_shapes, device=dev)] = 1
            kind[torch.tensor(um.socket_shapes, device=dev)] = 2
        else:
            body = wp.to_torch(env.model.shape_body)[: self.spw].long()  # world 0: global index = within-world
            kind[body < 0] = 2
            for b in held_bodies:
                kind[body == b] = 1
        self.kind = kind

    @torch.no_grad()
    def __call__(self):
        """(F (n, 3) world [N], tau (n, 3) world about the plug's origin [N m], count (n,), cable_f (n,) [N]):
        the contact wrench on the plug at the end of the last physics step."""
        env, c = self.env, self.contacts
        n, dev = env.num_envs, env.device
        env.solver.update_contacts(c)
        k = int(wp.to_torch(c.rigid_contact_count)[0].item())
        F = torch.zeros(n, 3, device=dev)
        tau = torch.zeros(n, 3, device=dev)
        cnt = torch.zeros(n, device=dev)
        cable_f = torch.zeros(n, device=dev)
        if k == 0:
            return F, tau, cnt, cable_f
        s0 = wp.to_torch(c.rigid_contact_shape0)[:k].long()
        s1 = wp.to_torch(c.rigid_contact_shape1)[:k].long()
        f = wp.to_torch(c.force)[:k, 0:3]
        p0 = wp.to_torch(c.rigid_contact_point0)[:k]
        p1 = wp.to_torch(c.rigid_contact_point1)[:k]
        ok = (s0 >= 0) & (s1 >= 0)
        w = torch.where(ok, s0, s1).clamp_min(0) // self.spw
        k0, k1 = self.kind[s0.clamp_min(0) % self.spw], self.kind[s1.clamp_min(0) % self.spw]
        plug = ok & (((k0 == 1) & (k1 == 2)) | ((k0 == 2) & (k1 == 1)))
        sign = torch.where(k0 == 1, 1.0, -1.0)[:, None]
        fp = f * sign  # on the plug
        pw = torch.where((k0 == 2)[:, None], p0, p1)  # the socket side's point: world (static shape)
        r = pw - env.p_true[w]
        m = plug[:, None].float()
        F.index_add_(0, w, fp * m)
        tau.index_add_(0, w, torch.linalg.cross(r, fp) * m)
        cnt.index_add_(0, w, plug.float())
        cab = ok & (((k0 == 3) & (k1 == 2)) | ((k0 == 2) & (k1 == 3)))
        cable_f.index_add_(0, w, torch.linalg.vector_norm(f, dim=-1) * cab.float())
        return F, tau, cnt, cable_f
