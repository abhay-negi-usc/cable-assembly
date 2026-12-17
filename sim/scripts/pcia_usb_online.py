"""Idea 1 end to end: the cable-held USB-A insertion with the socket localised by touch, the env's tap routine's taps
registered against the CAD clearance (cable_assembly_sim.pcia.register) in place of its plate-edge fit
(env._tap_solve), then the peck search or a policy from the corrected estimate. One episode per world, frozen at
its first end (as newton_usb_cable_failures.py).

    --localize none       the prior estimate (as D2 was trained and evaluated)
    --localize tap        env.tap_localize as it is (its plate-edge circle and plane fit)
    --localize register   the same taps, registered (socket + the in-hand bias)

    ./run_usb.sh python scripts/pcia_usb_online.py --mode peck --localize register
    ./run_usb.sh python scripts/pcia_usb_online.py --mode policy --localize register --checkpoint <D2>/model_1400.pt
"""

import argparse
import dataclasses
import json
import os
import sys
import time

from cable_assembly_sim.newton_usb_cable.env import CableEnvCfg, UsbCableEnv  # first: configures newton

import numpy as np
import torch

from cable_assembly_sim.newton_usb.env import rot_to_rotvec
from cable_assembly_sim.pcia.clearance import Clearance, so3_exp
from cable_assembly_sim.pcia.contact import PlugContactWrench
from cable_assembly_sim.pcia.register import Registrar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_usb_cable_failures import build_cfg  # noqa: E402
from pcia_usb_sweeps import D2, set_socket_estimate  # noqa: E402

TIP = torch.tensor([0.0, 0.0, -4.837])


class TapRegistration:
    """Buffers each world's tap-phase observations (measured plug pose, measured contact force) and, when its taps
    end, registers them and sets the env's socket estimate (replacing env._tap_solve)."""

    def __init__(self, env, reg, n_con=48, n_free=48, f_on=1.5, f_off=0.5, persist=2, max_steps=800, seed=0):
        n, dev = env.num_envs, env.device
        self.env, self.reg = env, reg
        self.n_con, self.n_free, self.f_on, self.f_off, self.persist = n_con, n_free, f_on, f_off, persist
        self.P = torch.zeros(n, max_steps, 6, device=dev)  # measured plug [mm, deg]
        self.F = torch.zeros(n, max_steps, device=dev)  # measured contact force magnitude [N]
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.bias = torch.zeros(n, 3, device=dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.calls, self.secs = 0, 0.0
        self.handoff = None
        env._tap_solve = self.solve

    def reset(self, ids):
        self.k[ids] = 0
        self.bias[ids] = (torch.rand(len(ids), 3, device=self.env.device, generator=self.gen) * 2 - 1) * 0.3

    def record(self, F_plug):
        """After a step: append the tapping worlds' measured plug pose and force."""
        env = self.env
        live = (env.t_phase < 4) & (self.k < self.P.shape[1])
        if not live.any():
            return
        i = live.nonzero(as_tuple=False).squeeze(-1)
        R_m = env.R_true[i] @ env.R_D[i]
        p_m = env.p_true[i] + (env.R_true[i] @ env.p_D[i][..., None])[..., 0]
        Fm = F_plug[i] + torch.randn(len(i), 3, device=env.device, generator=self.gen) * 0.3 + self.bias[i]
        self.P[i, self.k[i]] = torch.cat((p_m * 1e3, torch.rad2deg(rot_to_rotvec(R_m))), -1)
        self.F[i, self.k[i]] = torch.linalg.vector_norm(Fm, dim=-1)
        self.k[i] += 1

    def solve(self, ids):
        env, dev = self.env, self.env.device
        t0 = time.time()
        N = self.n_con + self.n_free
        Ps, cons, frees = [], [], []
        for w in ids.tolist():
            k = int(self.k[w])
            P, F = self.P[w, :k], self.F[w, :k]
            on = F > self.f_on
            for _ in range(self.persist - 1):  # the force must stay up (one step over can be noise)
                on = on & torch.cat((torch.zeros(1, dtype=torch.bool, device=dev), on[:-1]))
            ci = on.nonzero(as_tuple=False).squeeze(-1)
            fi = (F < self.f_off).nonzero(as_tuple=False).squeeze(-1)
            if len(ci) > self.n_con:
                ci = ci[torch.linspace(0, len(ci) - 1, self.n_con, device=dev).round().long()]
            if len(fi) > self.n_free:
                low = fi[torch.argsort(P[fi, 2])[: self.n_free // 2]]
                rest = fi[~torch.isin(fi, low)]
                spread = rest[torch.linspace(0, len(rest) - 1, self.n_free - len(low), device=dev).round().long()]
                fi = torch.cat((low, spread))
            pick = torch.cat((ci, fi))
            Pp = torch.zeros(N, 6, device=dev)
            Pp[:len(pick)] = P[pick]
            cm = torch.zeros(N, dtype=torch.bool, device=dev)
            fm = torch.zeros(N, dtype=torch.bool, device=dev)
            cm[:len(ci)], fm[len(ci):len(pick)] = True, True
            Ps.append(Pp), cons.append(cm), frees.append(fm)
        # Called from env.step, under inference mode: the fit needs autograd, so it runs outside it on copies.
        with torch.inference_mode(False):
            P = torch.stack(Ps).clone()
            Ri, ti = so3_exp(torch.deg2rad(P[..., 3:])), P[..., :3]
            R0, t0_ = env.R_obs[ids].clone(), env.p_obs[ids].clone() * 1e3
            R, t, loss, econ, _ = self.reg.fit(R0, t0_, Ri, ti, torch.stack(cons).clone(), torch.stack(frees).clone())
        set_socket_estimate(env, ids, R, t * 1e-3)
        env.tap_shift = getattr(env, "tap_shift", torch.zeros(env.num_envs, device=dev))
        env.tap_shift[ids] = torch.linalg.vector_norm(t - t0_, dim=-1) * 1e-3
        if self.handoff is not None:
            self.handoff.start(ids)
        self.calls += 1
        self.secs += time.time() - t0


class LiftHandoff:
    """The hand-over from the tap routine to the peck search, done right. The env's (as `_tap_solve` leaves it) has two
    flaws, found here on 2026-12-16 by tracing worlds localised to < 1 mm that never seated:
      1. no lift: the plug still presses on its last tap (often on the panel by the plate's edge) when the search's
         sideways move starts, so it is dragged in contact into the 1.3 mm edge;
      2. an open-loop move: the search counts its offset `s_off` down by each commanded step, but the target can lead
         the plug by only 3 mm (max_lead) and the plug trails through the cable, so after a long move (up to 28 mm
         from the last tap) `s_off` reads 0 with the plug still 3-7 mm from the estimated centre, and the spiral
         searches round the wrong place (a world with a 0.08 mm estimate ended its spiral 7 mm off).
    This lifts (`lift` steps of a full upward action: +0.6 mm a step over the base push), then travels in closed loop:
    the believed plug steered to the estimate's axis at height (at most 1 mm a step) until within `tol` [mm], then
    hands the spiral its measured offset."""

    def __init__(self, env, lift=8, tol=0.3, max_travel=80):
        self.env, self.lift, self.tol, self.max_travel = env, lift, tol, max_travel
        n, dev = env.num_envs, env.device
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)  # 0 off, 1 lift, 2 travel
        self.cnt = torch.zeros(n, dtype=torch.long, device=dev)

    def start(self, ids):
        self.phase[ids] = 1
        self.cnt[ids] = 0
        self.env.s_phase[ids] = 3  # the peck search adds nothing meanwhile

    def _rel(self):
        env = self.env
        return (env.R_obs.mT @ (env.p_bel - env.p_obs)[..., None])[..., 0] * 1e3  # [mm], estimate frame

    def action(self, act):
        on = self.phase > 0
        if not on.any():
            return act
        act = act.clone()
        lift = self.phase == 1
        act[lift] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=act.device)
        tr = self.phase == 2
        if tr.any():
            xy = (-self._rel()[:, 0:2]).clamp(-1.0, 1.0)  # [mm a step] = action units (pos_scale 1 mm)
            a = torch.zeros_like(act)
            a[:, 0:2] = xy
            a[:, 2] = self.env.cfg.base_push  # cancels the base push: hold the height
            act[tr] = a[tr]
        return act

    def tick(self):
        env = self.env
        on = self.phase > 0
        if not on.any():
            return
        self.cnt[on] += 1
        to_travel = (self.phase == 1) & (self.cnt >= self.lift)
        self.phase[to_travel] = 2
        self.cnt[to_travel] = 0
        tr = self.phase == 2
        if tr.any():
            rel = self._rel()
            there = tr & ((torch.linalg.vector_norm(rel[:, 0:2], dim=-1) < self.tol) | (self.cnt >= self.max_travel))
            if there.any():
                self.phase[there] = 0
                env.s_off[there] = rel[there, 0:2]  # the spiral starts from where the plug really is
                env.s_k[there] = 0
                env.s_phase[there] = 0  # probe: descend here
                env.s_contact[there] = 0
                env.s_touched[there] = False


def tip_error(env):
    """The lateral tip error [mm] of the env's current socket estimate (as pcia_usb_register_eval.tip_error)."""
    tip = TIP.to(env.device) * 1e-3
    q = (env.R_D.mT @ (tip - env.p_D)[..., None])[..., 0]
    e = (env.R_obs @ q[..., None])[..., 0] + env.p_obs - tip
    return torch.linalg.vector_norm(e[:, :2], dim=-1) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("peck", "policy"), required=True)
    ap.add_argument("--localize", choices=("none", "tap", "register"), required=True)
    ap.add_argument("--checkpoint", default=D2)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--episode_s", type=float, default=None, help="default: 25 s (peck), the run's (policy)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--guesses", type=int, default=24)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--no_lift", action="store_true", help="hand over to the search without lifting (the env's way)")
    ap.add_argument("--err", type=float, nargs=5, default=None, metavar=("XY_MM", "Z_MM", "TILT_DEG", "YAW_DEG", "GRASP"),
                    help="override the pose-error half-widths (the 'ceiling' test: start from a registration-like residual); "
                         "GRASP scales the in-hand knowledge error (0: none)")
    # (tap-routine agent, 2026-12-16: the env's tap routine has new defaults -- closed-loop hand-over, verified sink,
    # rotations held; env.LEGACY_TAPS restores the old -- see docs/pcia_notes/tap_routine.md)
    ap.add_argument("--env_taps", choices=("fixed", "legacy"), default=None,
                    help="the env's tap routine: legacy = as before 2026-12-16 (env.LEGACY_TAPS), fixed = the env's "
                         "defaults. Default: legacy when this script's LiftHandoff runs (without --no_lift), else fixed")
    ap.add_argument("--env_set", nargs="*", default=[], help="CableEnvCfg overrides, key=value (python literals)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/media/rp/Elements1/abhay_ws/cable-assembly/pcia/usb_online")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cfg_env = json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "config.json")))["env"]
    cfg = build_cfg(cfg_env, a.num_envs)
    ep_s = a.episode_s or (25.0 if a.mode == "peck" else cfg.episode_s)
    cfg = dataclasses.replace(cfg, episode_s=ep_s)
    if a.localize != "none":
        try:
            from cable_assembly_sim.newton_usb_cable.env import LEGACY_TAPS
        except ImportError:  # an env without the 2026-12-16 tap flags: its tap routine IS the legacy one
            LEGACY_TAPS = {}
        legacy = (a.env_taps or ("fixed" if a.no_lift else "legacy")) == "legacy"
        cfg = dataclasses.replace(cfg, tap_localize=True, pos_bounds=CableEnvCfg().pos_bounds,
                                  **(LEGACY_TAPS if legacy else {}))
    for kv in a.env_set:
        import ast
        k_, v_ = kv.split("=", 1)
        cfg = dataclasses.replace(cfg, **{k_: ast.literal_eval(v_)})
    if a.err is not None:
        xy, zz, tilt, yaw, g = a.err
        e = cfg.errors
        cfg = dataclasses.replace(cfg, errors=dataclasses.replace(
            e, target_xy=xy * 1e-3, target_z=zz * 1e-3, target_tilt_deg=tilt, target_yaw_deg=yaw,
            grasp_y=e.grasp_y * g, grasp_z=e.grasp_z * g, grasp_rot_deg=e.grasp_rot_deg * g, grasp_roll_deg=e.grasp_roll_deg * g))
    env = UsbCableEnv(cfg)
    env.cfg.noise_scale = a.scale
    n, dev = env.num_envs, env.device
    policy = None
    if a.mode == "policy":
        from newton_usb_eval import load
        policy = load(env, a.checkpoint)
    cw = PlugContactWrench(env)
    tr = None
    if a.localize == "register":
        C = Clearance(dev, n_plug=1200, n_sock=1200)
        tr = TapRegistration(env, Registrar(C, guesses=a.guesses, iters=a.iters, seed=a.seed), seed=a.seed)
    handoff = None
    if a.localize != "none" and not a.no_lift:
        handoff = LiftHandoff(env)
        if tr is not None:
            tr.handoff = handoff
        else:  # the env's own fit, then the same lift
            orig = env._tap_solve

            def solve_then_lift(ids_):
                orig(ids_)
                handoff.start(ids_)

            env._tap_solve = solve_then_lift
    t_start = time.time()
    ids = torch.arange(n, device=dev)
    with torch.inference_mode():
        env._reset(ids)
        env._read()
        env._obs = env._observe(reset_ids=ids)
        obs = env.get_observations()
        if tr is not None:
            if not hasattr(env, "t_phase"):
                env._tap_init()
            tr.reset(ids)
        if policy is not None:
            policy.reset()
        err0 = tip_error(env)
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.zeros(n, dtype=torch.long, device=dev)  # 0 running/timeout, 1 seated, 2 failed (slip), 3 void
        t_seat = torch.full((n,), -1.0, device=dev)
        err_loc = torch.full((n,), float("nan"), device=dev)
        loc_done_t = torch.full((n,), -1.0, device=dev)
        steps = env.max_episode_length - 1
        for t in range(steps):
            act = policy(obs) if policy is not None else torch.zeros(n, 6, device=dev)
            if handoff is not None:
                act = handoff.action(act)
            obs, _, dones, _ = env.step(act)
            if handoff is not None:
                handoff.tick()
            F, _, _, _ = cw()
            if tr is not None:
                tr.record(F)
            if hasattr(env, "t_phase"):
                just = (env.t_phase >= 4) & (loc_done_t < 0) & ~ended
                if just.any():
                    loc_done_t[just] = (t + 1) * env.step_dt
                    err_loc[just] = tip_error(env)[just]
            seated = env.plug_state()[3]
            live = ~ended
            new_seat = live & seated & (t_seat < 0)
            t_seat[new_seat] = (t + 1) * env.step_dt
            fail = live & dones & ~env.voided & (env.episode_length_buf == 0) & (t + 1 < steps)
            void = live & env.voided
            outcome[fail] = 2
            outcome[void] = 3
            ended |= fail | void
            if t % 100 == 0:
                print(f"  step {t}/{steps}: seated {seated[~ended].float().mean():.2f}, localised "
                      f"{(loc_done_t > 0).float().mean():.2f} ({time.time() - t_start:.0f} s)", flush=True)
        seated = env.plug_state()[3]
        outcome[~ended & seated] = 1
    o = outcome.cpu().numpy()
    loc = ~torch.isnan(err_loc)
    res = dict(mode=a.mode, localize=a.localize, lift_handoff=handoff is not None, err_override=a.err, env_taps=a.env_taps, env_set=a.env_set,
               env_tap=dict(handoff=getattr(cfg, "tap_handoff", "legacy"), sink=getattr(cfg, "tap_sink", "legacy"),
                            hold_rotation=getattr(cfg, "tap_hold_rotation", False)),
               scale=a.scale, episode_s=ep_s, n=n,
               seated=round(float((o == 1).mean()), 4), failed_slip=round(float((o == 2).mean()), 4),
               voided=round(float((o == 3).mean()), 4),
               se=round(float(np.sqrt((o == 1).mean() * (1 - (o == 1).mean()) / n)), 4),
               time_to_seat_median_s=round(float(t_seat[t_seat > 0].median()), 2) if (t_seat > 0).any() else None,
               prior_lateral_tip_err_mm=dict(median=round(float(err0.median()), 3), mean=round(float(err0.mean()), 3)),
               localised_share=round(float(loc.float().mean()), 3),
               localised_lateral_tip_err_mm=(dict(median=round(float(err_loc[loc].median()), 3),
                                                  mean=round(float(err_loc[loc].mean()), 3),
                                                  under_1mm=round(float((err_loc[loc] < 1).float().mean()), 3),
                                                  under_2mm=round(float((err_loc[loc] < 2).float().mean()), 3))
                                             if loc.any() else None),
               localisation_time_median_s=round(float(loc_done_t[loc_done_t > 0].median()), 2) if (loc_done_t > 0).any() else None,
               registration_calls=tr.calls if tr else 0, registration_s=round(tr.secs, 1) if tr else 0,
               wall_s=round(time.time() - t_start, 1))
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(a.out, exist_ok=True)
    etag = "" if a.err is None else "_err" + "-".join(f"{v:g}" for v in a.err)
    path = os.path.join(a.out, f"{a.mode}_{a.localize}{'_nolift' if a.no_lift else ''}{etag}_x{a.scale:g}_s{a.seed}.json")
    json.dump(res, open(path, "w"), indent=1)
    np.savez(path[:-5] + ".npz", outcome=o, t_seat=t_seat.cpu().numpy(), err0=err0.cpu().numpy(),
             err_loc=err_loc.cpu().numpy(), loc_t=loc_done_t.cpu().numpy())
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
