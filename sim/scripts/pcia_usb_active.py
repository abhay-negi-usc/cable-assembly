"""Active tapping for the cable-held USB-A insertion (docs/pcia_notes/active_tapping.md): a particle filter over the
socket's pose (cable_assembly_sim.pcia.active.TapFilter), each tap placed where its particles disagree most about the
touch height, stopped once the tip's position is pinned down; then the estimate is set, the plug lifts and travels
to it in closed loop (pcia_usb_online.LiftHandoff), and the peck search or D2 inserts. One episode per world.

The tap, per world (the peck search paused meanwhile; actions in mm a step, world frame, turned into the observed
socket's frame the env's actions are in, its base push cancelled):
    descend  lower 0.5 mm a step over the target xy until the measured contact force (true contact force + 0.3 N
             noise + a per-episode bias) passes f_on for 2 steps: the touch (the measured plug pose then)
    dwell    hold 2 steps; update the filter with the touch; if the plug is in the opening (below the estimated face
             by > 1.5 mm): done; if the tip is pinned (lateral std < tol_xy, height < tol_z) or max_taps: done;
             else choose the next tap
    lift     up 1 mm a step to z_safe (above every surface the particles predict at the next tap, and the last touch)
    move     to the next tap's xy at z_safe, closed loop (at most 1 mm a step)

    ./run_usb.sh python scripts/pcia_usb_active.py --mode peck --episode_s 40 --num_envs 1024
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
from cable_assembly_sim.pcia.active import TIP_Z, HeightMap, TapFilter
from cable_assembly_sim.pcia.contact import PlugContactWrench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_usb_cable_failures import build_cfg  # noqa: E402
from pcia_usb_online import LiftHandoff, tip_error  # noqa: E402
from pcia_usb_sweeps import set_socket_estimate  # noqa: E402

FACE_ABOVE_ORIGIN = 6.2 - TIP_Z
"""The plug origin's height above the socket's when its tip is at the face (6.2 mm) [mm]."""
IN_OPENING_ABOVE_ORIGIN = 3.9 - TIP_Z
"""A touch with the tip below 3.9 mm (1 mm under the panel's top, 4.9) can only be inside the shell. v2 used 1.5 mm
below the face (tip 4.7 mm), the panel's level: panel taps read as "in the opening" (the env's false-sink trap)."""


class ActiveTapper:
    def __init__(self, env, tf: TapFilter, handoff: LiftHandoff, f_on=1.5, max_taps=10, tol_xy=1.0, tol_z=0.3,
                 descend=0.5, fast=1.5, move=2.0, arrive=1.0, max_descend=(140, 60), min_mass=0.7, seed=0):
        self.env, self.tf, self.ho = env, tf, handoff
        self.f_on, self.max_taps, self.tol_xy, self.tol_z = f_on, max_taps, tol_xy, tol_z
        self.descend, self.max_descend, self.min_mass = descend, max_descend, min_mass
        self.fast, self.move, self.arrive = fast, move, arrive
        self.z_slow = torch.full((env.num_envs,), 1e9, device=env.device)  # [mm] descend fast above this
        n, dev = env.num_envs, env.device
        self.dev = dev
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)  # 0 off, 1 descend, 2 dwell, 3 lift, 4 move
        self.cnt = torch.zeros(n, dtype=torch.long, device=dev)
        self.over = torch.zeros(n, dtype=torch.long, device=dev)  # steps the force has been over f_on
        self.target = torch.zeros(n, 2, device=dev)  # [mm] world xy
        self.z_safe = torch.zeros(n, device=dev)
        self.taps = torch.zeros(n, dtype=torch.long, device=dev)
        self.hist = torch.full((n, max_taps + 1, 2), 1e6, device=dev)
        self.touch = torch.zeros(n, 6, device=dev)  # the measured plug at the touch [mm, deg]
        self.bias = torch.zeros(n, 3, device=dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.done_t = torch.full((n,), -1.0, device=dev)
        self.engaged = torch.zeros(n, dtype=torch.bool, device=dev)
        self.spread = torch.full((n, 3), float("nan"), device=dev)  # lateral std, height std, the mode's mass
        self.phase_steps = torch.zeros(n, 5, device=dev)  # steps spent in each phase (0 unused)

    def reset(self, ids):
        env = self.env
        self.tf.reset(ids, env.R_obs[ids], env.p_obs[ids] * 1e3)
        self.phase[ids] = 1
        self.cnt[ids], self.over[ids], self.taps[ids] = 0, 0, 0
        self.target[ids] = env.p_bel[ids, 0:2] * 1e3
        # first tap: fast down to 1.5 mm above the highest plate top the prior allows (+-bounds z), then slow
        self.z_slow[ids] = env.p_obs[ids, 2] * 1e3 + self.tf.b[2] + (6.65 - TIP_Z) + 1.5
        self.hist[ids] = 1e6
        self.bias[ids] = (torch.rand(len(ids), 3, device=self.dev, generator=self.gen) * 2 - 1) * 0.3
        self.done_t[ids] = -1.0
        self.engaged[ids] = False
        env.s_phase[ids] = 3  # the peck search adds nothing while tapping

    def _meas(self):
        env = self.env
        R_m = env.R_true @ env.R_D
        p_m = env.p_true + (env.R_true @ env.p_D[..., None])[..., 0]
        return R_m, p_m * 1e3

    def action(self, act):
        on = self.phase > 0
        if not on.any():
            return act
        env = self.env
        pb = env.p_bel * 1e3
        d = torch.zeros(env.num_envs, 3, device=self.dev)
        xy = (self.target - pb[:, 0:2]).clamp(-self.move, self.move)
        ph = self.phase
        d[:, 0:2] = torch.where(((ph == 1) | (ph == 4))[:, None], xy, torch.zeros_like(xy))
        rate = torch.where(pb[:, 2] > self.z_slow, torch.full_like(d[:, 2], self.fast), torch.full_like(d[:, 2], self.descend))
        d[:, 2] = torch.where(ph == 1, -rate, d[:, 2])
        d[:, 2] = torch.where(ph == 3, torch.ones_like(d[:, 2]), d[:, 2])
        d[:, 2] = torch.where(ph == 4, (self.z_safe - pb[:, 2]).clamp(-1.0, 1.0), d[:, 2])
        a = torch.zeros_like(act)
        a[:, 0:3] = (env.R_obs.mT @ d[..., None])[..., 0]
        a[:, 2] = a[:, 2] + env.cfg.base_push  # cancel the base push: the net motion is d
        return torch.where(on[:, None], a, act)

    def tick(self, F_plug, t_s):
        on = self.phase > 0
        if not on.any():
            return
        env = self.env
        Fm = torch.linalg.vector_norm(F_plug + torch.randn(F_plug.shape, device=self.dev, generator=self.gen) * 0.3
                                      + self.bias, dim=-1)
        R_m, p_m = self._meas()
        pb = env.p_bel * 1e3
        self.cnt[on] += 1
        self.phase_steps[on, self.phase[on]] += 1
        # descend -> dwell at the touch
        de = self.phase == 1
        self.over = torch.where(de & (Fm > self.f_on), self.over + 1, torch.zeros_like(self.over))
        touch = de & (self.over >= 2)
        if touch.any():
            self.touch[touch] = torch.cat((p_m[touch], torch.rad2deg(rot_to_rotvec(R_m[touch]))), -1)
            self.phase[touch], self.cnt[touch] = 2, 0
        lim = torch.where(self.taps == 0, self.max_descend[0], self.max_descend[1])
        lost = de & ~touch & (self.cnt > lim)  # nothing below: give up, keep the estimate
        if lost.any():
            self._finish(lost.nonzero(as_tuple=False).squeeze(-1), t_s, engaged=False)
        # dwell -> update, decide
        dw = (self.phase == 2) & (self.cnt >= 2)
        if dw.any():
            ids = dw.nonzero(as_tuple=False).squeeze(-1)
            T = self.touch[ids]
            Rt = _rotvec_deg_to_R(T[:, 3:])
            self.tf.update(ids, T[:, 0:2], Rt, T[:, 2])
            self.hist[ids, self.taps[ids]] = T[:, 0:2]
            self.taps[ids] += 1
            R, t, sxy, sz, mass = self.tf.estimate(ids)
            self.spread[ids] = torch.stack((sxy, sz, mass), -1)
            in_opening = T[:, 2] < t[:, 2] + IN_OPENING_ABOVE_ORIGIN
            pinned = (sxy < self.tol_xy) & (sz < self.tol_z) & (mass > self.min_mass)
            fin = in_opening | pinned | (self.taps[ids] >= self.max_taps)
            if fin.any():
                self._finish(ids[fin], t_s, engaged=in_opening[fin], est=(R[fin], t[fin]))
            go = ids[~fin]
            if len(go):
                tipc = (R[~fin] @ torch.tensor([0.0, 0.0, TIP_Z], device=self.dev)) + t[~fin]
                xy, score, zk = self.tf.select(go, R_m[go], tipc[:, 0:2], avoid=self.hist[go], here=pb[go, 0:2])
                w = self.tf.weights(go)
                ztop = _wquantile(zk, w, 0.98)  # the particles' surface there, 98th weighted percentile
                self.target[go] = xy
                self.z_safe[go] = torch.maximum(ztop, self.touch[go, 2]) + 1.0
                self.z_slow[go] = ztop + 1.5
                self.phase[go], self.cnt[go] = 3, 0
        # lift -> move -> descend
        lf = (self.phase == 3) & (pb[:, 2] >= self.z_safe - 0.2)
        self.phase[lf], self.cnt[lf] = 4, 0
        mv = (self.phase == 4) & ((torch.linalg.vector_norm(self.target - pb[:, 0:2], dim=-1) < self.arrive) | (self.cnt > 40))
        self.phase[mv], self.cnt[mv] = 1, 0
        self.over[mv] = 0

    def _finish(self, ids, t_s, engaged, est=None):
        if not torch.is_tensor(engaged):
            engaged = torch.full((len(ids),), bool(engaged), device=self.dev)
        R, t = est if est is not None else self.tf.estimate(ids)[:2]
        set_socket_estimate(self.env, ids, R, t * 1e-3)
        self.phase[ids] = 0
        self.done_t[ids] = t_s
        self.engaged[ids] = engaged
        go_in = ids[engaged]
        if len(go_in):
            self.env.s_phase[go_in] = 3  # in the opening: the base push inserts
        lift = ids[~engaged]
        if len(lift):
            self.ho.start(lift)


def _wquantile(x, w, q):
    """Weighted quantile along the last axis: x, w (W, K) -> (W,)."""
    xs, i = x.sort(-1)
    cw = torch.cumsum(torch.gather(w, -1, i), -1)
    j = (cw < q * cw[..., -1:]).sum(-1).clamp(max=x.shape[-1] - 1)
    return torch.gather(xs, -1, j[..., None])[..., 0]


def _rotvec_deg_to_R(rv):
    from cable_assembly_sim.pcia.clearance import so3_exp
    return so3_exp(torch.deg2rad(rv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("peck", "policy"), default="peck")
    ap.add_argument("--checkpoint", default="logs/pcia/d2/model_1400.pt")
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--episode_s", type=float, default=40.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--particles", type=int, default=512)
    ap.add_argument("--no_fresh", action="store_true", help="policy mode: keep D2's GRU state and history at the hand-over")
    ap.add_argument("--max_taps", type=int, default=10)
    ap.add_argument("--tol_xy", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="logs/pcia/active")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cfg_env = json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "config.json")))["env"]
    cfg = build_cfg(cfg_env, a.num_envs)
    cfg = dataclasses.replace(cfg, episode_s=a.episode_s, tap_localize=False, pos_bounds=CableEnvCfg().pos_bounds)
    env = UsbCableEnv(cfg)
    env.cfg.noise_scale = a.scale
    n, dev = env.num_envs, env.device
    policy = None
    if a.mode == "policy":
        from newton_usb_eval import load
        policy = load(env, a.checkpoint)
    cw = PlugContactWrench(env)
    hm = HeightMap(dev)
    tf = TapFilter(hm, n, K=a.particles, sigma=a.sigma, seed=a.seed)
    ho = LiftHandoff(env)
    tp = ActiveTapper(env, tf, ho, max_taps=a.max_taps, tol_xy=a.tol_xy, seed=a.seed)
    t_start = time.time()
    ids = torch.arange(n, device=dev)
    with torch.inference_mode():
        env._reset(ids)
        env._read()
        env._obs = env._observe(reset_ids=ids)
        obs = env.get_observations()
        if not hasattr(env, "s_phase"):
            env._search_init()
        if policy is not None:
            policy.reset()
        err0 = tip_error(env)
        tp.reset(ids)
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.zeros(n, dtype=torch.long, device=dev)  # 0 running/timeout, 1 seated, 2 failed (slip), 3 void
        t_seat = torch.full((n,), -1.0, device=dev)
        err_loc = torch.full((n,), float("nan"), device=dev)
        steps = env.max_episode_length - 1
        for t in range(steps):
            act = policy(obs) if policy is not None else torch.zeros(n, 6, device=dev)
            act = ho.action(tp.action(act))
            obs, _, dones, _ = env.step(act)
            F, _, _, _ = cw()
            tp.tick(F, (t + 1) * env.step_dt)
            was = ho.phase > 0
            ho.tick()
            if policy is not None and not a.no_fresh:
                # Fresh start for D2 once the hand-over is done (or tapping ended in the opening): its GRU never saw
                # taps in training; reset its state and the env's observation history to the present frame.
                fresh = (was & (ho.phase == 0)) | ((tp.done_t == (t + 1) * env.step_dt) & tp.engaged)
                if fresh.any() and policy.h is not None:
                    h_ = policy.h if not isinstance(policy.h, tuple) else policy.h[0]
                    h_[:, fresh] = 0.0
                    env.hist_pose[fresh] = env.hist_pose[fresh, -1:].expand(-1, env.cfg.history, -1)
            just = (tp.done_t > 0) & torch.isnan(err_loc) & ~ended
            if just.any():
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
                      f"{(tp.done_t > 0).float().mean():.2f}, taps {tp.taps.float().mean():.1f} "
                      f"({time.time() - t_start:.0f} s)", flush=True)
        seated = env.plug_state()[3]
        outcome[~ended & seated] = 1
    o = outcome.cpu().numpy()
    loc = ~torch.isnan(err_loc)
    st = lambda x: dict(median=round(float(x.median()), 3), mean=round(float(x.mean()), 3),  # noqa: E731
                        under_1mm=round(float((x < 1).float().mean()), 3), under_2mm=round(float((x < 2).float().mean()), 3))
    res = dict(mode=a.mode, method="active", fresh_start=(a.mode == "policy" and not a.no_fresh), particles=a.particles, max_taps=a.max_taps, tol_xy=a.tol_xy,
               sigma=a.sigma, scale=a.scale, episode_s=a.episode_s, n=n,
               seated=round(float((o == 1).mean()), 4), failed_slip=round(float((o == 2).mean()), 4),
               voided=round(float((o == 3).mean()), 4),
               se=round(float(np.sqrt((o == 1).mean() * (1 - (o == 1).mean()) / n)), 4),
               time_to_seat_median_s=round(float(t_seat[t_seat > 0].median()), 2) if (t_seat > 0).any() else None,
               seated_by_s={f"{T:g}": round(float(((t_seat > 0) & (t_seat <= T)).float().mean()), 4) for T in (25, 30, 40, 50, 60) if T <= a.episode_s},
               prior_lateral_tip_err_mm=st(err0), localised_share=round(float(loc.float().mean()), 3),
               localised_lateral_tip_err_mm=st(err_loc[loc]) if loc.any() else None,
               localisation_time_median_s=round(float(tp.done_t[tp.done_t > 0].median()), 2) if (tp.done_t > 0).any() else None,
               taps_mean=round(float(tp.taps.float().mean()), 2),
               steps_per_phase_mean=dict(zip(("descend", "dwell", "lift", "move"), [round(float(v), 1) for v in tp.phase_steps[:, 1:].mean(0)])), engaged_while_tapping=round(float(tp.engaged.float().mean()), 3),
               wall_s=round(time.time() - t_start, 1))
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.mode}_active{a.tag}_x{a.scale:g}_s{a.seed}.json")
    json.dump(res, open(path, "w"), indent=1)
    np.savez(path[:-5] + ".npz", outcome=o, t_seat=t_seat.cpu().numpy(), err0=err0.cpu().numpy(),
             err_loc=err_loc.cpu().numpy(), loc_t=tp.done_t.cpu().numpy(), taps=tp.taps.cpu().numpy(),
             spread=tp.spread.cpu().numpy(), engaged=tp.engaged.cpu().numpy())
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
