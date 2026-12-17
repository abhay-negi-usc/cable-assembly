"""Stall-triggered recovery wrapped around D2 (no retraining): the RCIM paper's execution logic ("Assembly Execution":
when progress stalls and the estimate is not in the seated mode, back out by a fraction of the trajectory and
re-approach; exploration noise moves the parts out of fixed points), on the cable-held USB-A insertion. Workstream
"d2-stalls" (docs/pcia_notes/d2_stalls.md); the failure analysis behind the detectors: scripts/pcia_usb_stall_analysis.py.

D2 (a GRU actor) is a residual on the env's base push and peck search. Its failures are stalls of that loop
(2048-episode sweep): a probe that touches and neither sinks nor reaches the search's 4 N "stuck" push (D2 holds
~2 N), a false "sunk" on the face or off the plate's edge (the search ends, nothing moves the plug again), and, rarer,
a plug stalled part-way in the opening. Two detectors, on signals the robot has (its search state, the hand's
measured push with the env's noise and bias, the in-hand camera's plug pose relative to the socket estimate, time):

  D1 probe stall      the search probing, touched (push > 1 N), no sink for `wp` s
  D2 post-search      the search ended, depth < `d_seat` mm (depth = the highest measured tip height at a contact
                      minus the current one: ~11 mm when seated), no new depth record > `dz` mm in `w` s

and the recoveries (actions overridden for a few steps; D2's actor still runs every step on its own observations,
so its GRU state stays consistent; the observation's last action is the one applied):

  retreat   lift `lift` mm along the estimated socket axis, hold `hold` steps (the paper's back-out by beta)
  then D1:  re-probe the same point (`retries` times), then the next spiral point (the env's own "stuck" move)
  then D2:  `d2_then` = straight (release to D2 + base push: the paper's re-approach), search (resume the spiral at
            the next point from the measured offset), auto (search if the depth record < `false_sink` mm, else straight)
  options   retilt: during the retreat, turn the plug's measured axis onto the estimated socket axis;
            noise: an exploration-noise burst (smooth lateral / rotational offsets) for `noise_s` s after the retreat

    scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_stall.py --variants none,full --num_envs 256
    scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_stall.py --variants full --num_envs 1024

One episode per world, frozen at its first end (as pcia_usb_online.py, whose `--localize none` run with --seed 7 is
the baseline: torch.manual_seed(seed), the env, the policy, then the episode). Several variants run in one process,
each from the same RNG state (the same worlds), so their outcomes pair up world by world.
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time

from cable_assembly_sim.newton_usb_cable.env import UsbCableEnv  # first: configures newton

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_usb_cable_failures import build_cfg  # noqa: E402

D2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "pcia", "d2", "model_1400.pt")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "pcia", "d2_stalls")
TIP_DEPTH = 4.837  # mm
SHELL_TOP_Z, PLUG_DY = 5.54, 0.456  # mm, socket frame
END_STATES = ["seated", "slip", "void", "face", "inside", "off_plate"]

BASE = dict(d1=False, wp=2.0, retries=1, d2=False, w=2.0, dz=0.3, d_seat=9.0, d2_then="auto", false_sink=3.0,
            lift=2.0, hold=3, retilt=False, noise_s=0.0, noise_mm=1.0, noise_deg=2.0, touch=1.0, search_force=0.0,
            takeover=False, t_take=0.0, r_visit=0.75, tol=0.3, keep_rot=False)
"""search_force > 0: the peck search's "stuck" push for this variant [N] (the env's is 4 N, above what D2 holds on
the face, ~2 N, so its probes rarely end on their own); 0 keeps the env's.
takeover: after a D1 stall, or a D2 stall with a depth record < false_sink (a false sink), the retreat is followed by
the COVERAGE SEARCH: the controller travels (closed loop on the believed plug, holding height) to the lowest-index
spiral point no contact has visited yet (within r_visit mm, D2's own contacts included), and probes it with the env's
peck search, D2's actions masked (keep_rot: its rotation kept), until a probe sinks; then D2 is in control again
for the insertion. t_take > 0: also take over any world still searching (not sunk) at t_take s."""
VARIANTS = {
    "none": {},
    "d1next": dict(d1=True, retries=0),  # probe timeout: the env's "stuck" move after wp s
    "d1retry": dict(d1=True, retries=1),  # retreat, re-probe the same point once, then move on
    "d2straight": dict(d2=True, d2_then="straight"),  # the paper's retreat + re-approach
    "d2search": dict(d2=True, d2_then="search"),
    "d2auto": dict(d2=True, d2_then="auto"),
    "full": dict(d1=True, retries=1, d2=True, d2_then="auto"),
    "full_tilt": dict(d1=True, retries=1, d2=True, d2_then="auto", retilt=True),
    "full_noise": dict(d1=True, retries=1, d2=True, d2_then="auto", noise_s=1.0),
    "sf2.5": dict(search_force=2.5),  # no recovery: only the search's stuck threshold lowered
    "sf2": dict(search_force=2.0),
    "sf2.5_full": dict(search_force=2.5, d1=True, retries=1, d2=True, d2_then="auto"),
    "sf2.5_d2auto": dict(search_force=2.5, d2=True, d2_then="auto"),
    "take": dict(d1=True, d2=True, d2_then="auto", takeover=True),  # coverage takeover on a stall
    "take_t12": dict(d1=True, d2=True, d2_then="auto", takeover=True, t_take=12.0),
    "take_rot": dict(d1=True, d2=True, d2_then="auto", takeover=True, keep_rot=True),
}


def parse_variant(spec):
    """'name' from VARIANTS, optionally with overrides: 'full:wp=3,lift=1.5'."""
    name, _, over = spec.partition(":")
    v = dict(BASE, **VARIANTS[name])
    for kv in filter(None, over.split(",")):
        k, val = kv.split("=")
        t = type(BASE[k])
        v[k] = (val.lower() in ("1", "true", "yes")) if t is bool else t(val)
    return v


def axis_angle_to(z_from, z_to):
    """Rotation vector (n, 3) turning unit vectors z_from onto z_to."""
    ax = torch.linalg.cross(z_from, z_to)
    s = torch.linalg.vector_norm(ax, dim=-1, keepdim=True)
    c = (z_from * z_to).sum(-1, keepdim=True)
    return ax / s.clamp_min(1e-9) * torch.atan2(s, c)


class StallRecovery:
    """Per-world stall detection and recovery around the policy (see the module doc). Call `action(act)` before
    env.step and `update(live)` after it."""

    def __init__(self, env, v, seed=0):
        self.env, self.v = env, v
        n, dev = env.num_envs, env.device
        self.gen = torch.Generator(device=dev).manual_seed(seed + 101)
        self.k_wp, self.k_w = max(1, round(v["wp"] / env.step_dt)), max(1, round(v["w"] / env.step_dt))
        self.k_lift = max(1, math.ceil(v["lift"] / (env.cfg.pos_scale * 1e3 * (1.0 - env.cfg.base_push))))
        self.k_noise = round(v["noise_s"] / env.step_dt)
        z = lambda dt=torch.long: torch.zeros(n, dtype=dt, device=dev)  # noqa: E731
        self.t = 0
        self.z_hi = torch.full((n,), -math.inf, device=dev)  # highest measured tip height at a contact [mm]
        self.touch_run = z()
        self.probe_t0 = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.probe_k = torch.full((n,), -1, dtype=torch.long, device=dev)  # the spiral index of the last D1
        self.probe_tries = z()
        self.depth_rec = torch.full((n,), -math.inf, device=dev)
        self.hist = torch.full((n, self.k_w + 1), -math.inf, device=dev)  # depth record, ring buffer
        self.hist_n = z()
        self.rec = z()  # 0 off, 1 lift, 2 hold, 3 noise
        self.rec_cnt = z()
        self.rec_then = z()  # after: 1 re-probe, 2 next probe, 3 straight, 4 search, 5 takeover
        self.n_d1, self.n_d2 = z(), z()
        self.n_then = torch.zeros(n, 6, dtype=torch.long, device=dev)
        self.t_first = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.noise_k0 = torch.zeros(n, 6, device=dev)
        self.noise_k1 = torch.zeros(n, 6, device=dev)
        self.noise_prev = torch.zeros(n, 6, device=dev)
        if not hasattr(env, "s_phase"):
            env._search_init()  # (the env builds the search's state lazily, at its first action)
        self.pts = env.s_pts  # the search's spiral points [mm], estimate frame (believed-plug offsets)
        self.visited = torch.zeros(n, len(self.pts), dtype=torch.bool, device=dev)
        self.take = torch.zeros(n, dtype=torch.bool, device=dev)
        self.trav = torch.zeros(n, dtype=torch.bool, device=dev)
        self.trav_j = z()
        self.trav_cnt = z()
        self.n_take = z()

    # ---- what the robot measures ------------------------------------------------------------------
    def measured(self):
        """The in-hand camera's plug (true x the episode's bias D) in the estimate frame: tip [mm] (n, 3), axis (n, 3)."""
        env = self.env
        R_m = env.R_true @ env.R_D
        p_m = env.p_true + (env.R_true @ env.p_D[..., None])[..., 0]
        Ro = env.R_obs.mT
        p = (Ro @ (p_m - env.p_obs)[..., None])[..., 0]
        R = Ro @ R_m
        return (p - R[:, :, 2] * TIP_DEPTH * 1e-3) * 1e3, R[:, :, 2]

    def believed(self):
        """The believed plug's lateral offset from the estimate [mm] (the peck search's frame: s_off, s_pts)."""
        env = self.env
        return (env.R_obs.mT @ (env.p_bel - env.p_obs)[..., None])[..., 0][:, 0:2] * 1e3

    # ---- per step ---------------------------------------------------------------------------------
    def action(self, act):
        env, v = self.env, self.v
        if self.take.any():
            act = act.clone()
            # Travelling to the next unvisited spiral point: closed loop on the believed plug, holding height.
            if self.trav.any():
                a = torch.zeros_like(act)
                a[:, 0:2] = (self.pts[self.trav_j] - self.believed()).clamp(-1.0, 1.0)  # 1 unit = pos_scale = 1 mm
                a[:, 2] = env.cfg.base_push
                act = torch.where(self.trav[:, None], a, act)
            # Probing under the takeover: the env's peck search alone (D2's actions masked).
            mask = self.take & ~self.trav & (self.rec == 0) & (env.s_phase < 3)
            if mask.any():
                keep = torch.zeros_like(act)
                if v["keep_rot"]:
                    keep[:, 3:6] = act[:, 3:6]
                act = torch.where(mask[:, None], keep, act)
        on = self.rec > 0
        if not on.any():
            return act
        act = act.clone()
        a = torch.zeros_like(act)
        lift = self.rec == 1
        a[:, 2] = torch.where(lift, torch.ones_like(a[:, 2]), torch.full_like(a[:, 2], env.cfg.base_push))
        if v["retilt"] and (on & (self.rec <= 2)).any():
            _, ax = self.measured()
            ez = torch.tensor([0.0, 0.0, 1.0], device=act.device).expand_as(ax)
            r = axis_angle_to(ax, ez)  # estimate frame [rad]
            a[:, 3:6] = (r / math.radians(env.cfg.rot_scale_deg)).clamp(-1.0, 1.0)
        nz = self.rec == 3
        if nz.any():
            a = torch.where(nz[:, None], self._noise() + torch.tensor([0, 0, env.cfg.base_push, 0, 0, 0.0],
                                                                       device=act.device), a)
        return torch.where(on[:, None], a, act)

    def _noise(self):
        """The sweeps' smooth exploration noise (knots every 10 steps, linear between), as the action realising it."""
        env, v = self.env, self.v
        ph = (self.rec_cnt % 10).float() / 10
        new = (self.rec_cnt % 10) == 0
        sig = torch.tensor([v["noise_mm"]] * 2 + [0.0] + [v["noise_deg"]] * 3, device=env.device)
        if new.any():
            self.noise_k0[new] = self.noise_k1[new]
            self.noise_k1[new] = torch.randn(int(new.sum()), 6, device=env.device, generator=self.gen) * sig
        o = self.noise_k0 + (self.noise_k1 - self.noise_k0) * ph[:, None]
        unit = torch.tensor([env.cfg.pos_scale * 1e3] * 3 + [env.cfg.rot_scale_deg] * 3, device=env.device)
        a = (o - self.noise_prev) / unit
        self.noise_prev = torch.where((self.rec == 3)[:, None], o, self.noise_prev)
        return a.clamp(-1.0, 1.0)

    def update(self, live):
        """After env.step: detectors, and the recoveries' state machine. live: worlds still in their first episode."""
        env, v = self.env, self.v
        self.t += 1
        tip, _ = self.measured()
        zt = tip[:, 2]
        push = env.meas_push  # the hand's measured push along the estimated axis (noise + per-episode bias)
        self.touch_run = torch.where(push > v["touch"], self.touch_run + 1, torch.zeros_like(self.touch_run))
        contact = self.touch_run >= 2
        self.z_hi = torch.where(contact & live, torch.maximum(self.z_hi, zt), self.z_hi)
        depth = self.z_hi - zt
        self.depth_rec = torch.where(torch.isfinite(self.z_hi), torch.maximum(self.depth_rec, depth), self.depth_rec)
        self.hist = torch.roll(self.hist, -1, 1)
        self.hist[:, -1] = self.depth_rec
        self.hist_n += 1

        # The recovery in progress: advance it.
        on = self.rec > 0
        if on.any():
            self.rec_cnt[on] += 1
            done_lift = (self.rec == 1) & (self.rec_cnt >= self.k_lift)
            self.rec[done_lift], self.rec_cnt[done_lift] = 2, 0
            done_hold = (self.rec == 2) & (self.rec_cnt >= v["hold"])
            if self.k_noise > 0:
                self.rec[done_hold], self.rec_cnt[done_hold] = 3, 0
                self.noise_prev[done_hold] = 0.0
                self.noise_k1[done_hold] = 0.0
                finish = (self.rec == 3) & (self.rec_cnt >= self.k_noise)
            else:
                finish = done_hold
            if finish.any():
                self._finish(finish.nonzero(as_tuple=False).squeeze(-1))

        # Coverage bookkeeping: spiral points a contact has visited (believed plug within r_visit).
        b = self.believed()
        if v["takeover"]:
            near = torch.cdist(b[:, None, :], self.pts[None].expand(len(b), -1, -1))[:, 0] < v["r_visit"]
            self.visited |= near & (contact & live)[:, None]
            # Travel: arrived (or gave up) -> probe there.
            if self.trav.any():
                self.trav_cnt[self.trav] += 1
                d = torch.linalg.vector_norm(self.pts[self.trav_j] - b, dim=-1)
                arr = self.trav & ((d < v["tol"]) | (self.trav_cnt >= 60))
                if arr.any():
                    i = arr.nonzero(as_tuple=False).squeeze(-1)
                    self.trav[i] = False
                    env.s_off[i] = b[i]
                    env.s_k[i] = self.trav_j[i].clamp(min=1)  # s_k > 0: the probe's faster descent
                    env.s_phase[i] = 0
                    env.s_touched[i] = False
                    env.s_contact[i] = 0
                    env.s_cnt[i] = 0
            # The env's own "stuck" move under the takeover: go to the next unvisited point instead.
            mv = self.take & ~self.trav & (self.rec == 0) & (env.s_phase == 2) & live
            if mv.any():
                self._travel(mv.nonzero(as_tuple=False).squeeze(-1))
            # Time trigger: still searching at t_take.
            if v["t_take"] > 0 and self.t * env.step_dt >= v["t_take"]:
                tt = live & (self.rec == 0) & ~self.take & (env.s_phase < 3)
                if tt.any():
                    self._start(tt.nonzero(as_tuple=False).squeeze(-1), 5)

        idle = live & (self.rec == 0) & ~self.trav
        ph = env.s_phase
        # D1: a probe touched and neither sank nor got stuck for wp s.
        probing = (ph == 0) & env.s_touched
        self.probe_t0 = torch.where(probing & (self.probe_t0 < 0), torch.full_like(self.probe_t0, self.t), self.probe_t0)
        self.probe_t0 = torch.where(probing, self.probe_t0, torch.full_like(self.probe_t0, -1))
        if v["d1"]:
            d1 = idle & probing & (self.t - self.probe_t0 >= self.k_wp)
            if d1.any():
                i = d1.nonzero(as_tuple=False).squeeze(-1)
                same = self.probe_k[i] == env.s_k[i]
                self.probe_tries[i] = torch.where(same, self.probe_tries[i] + 1, torch.ones_like(self.probe_tries[i]))
                self.probe_k[i] = env.s_k[i]
                retry = self.probe_tries[i] <= v["retries"]
                self._start(i, torch.where(retry, 1, 5 if v["takeover"] else 2))
                self.n_d1[i] += 1
        # D2: the search ended, not seated by depth, no depth progress for w s.
        if v["d2"]:
            prog = self.hist[:, -1] - self.hist[:, 0]
            d2 = (idle & (self.rec == 0) & (ph == 3) & (self.depth_rec < v["d_seat"]) & (self.hist_n > self.k_w)
                  & (prog < v["dz"]) & torch.isfinite(self.z_hi))
            if d2.any():
                i = d2.nonzero(as_tuple=False).squeeze(-1)
                mode = {"straight": 3, "search": 4}.get(v["d2_then"])
                if mode is None:  # auto
                    then = torch.where(self.depth_rec[i] < v["false_sink"], 5 if v["takeover"] else 4, 3)
                else:
                    then = torch.full_like(i, mode)
                self._start(i, then)
                self.n_d2[i] += 1

    def _start(self, i, then):
        env = self.env
        self.rec[i], self.rec_cnt[i], self.rec_then[i] = 1, 0, then
        env.s_phase[i] = 3  # the peck search adds nothing meanwhile
        self.probe_t0[i] = -1
        self.t_first[i] = torch.where(self.t_first[i] < 0, torch.full_like(i, self.t), self.t_first[i])
        self.n_then[i, then] += 1

    def _finish(self, i):
        env, then = self.env, self.rec_then[i]
        self.rec[i], self.rec_cnt[i] = 0, 0
        self.hist[i] = -math.inf  # w s must pass again before the next D2
        self.hist_n[i] = 0
        Ro = env.R_obs[i].mT
        off = (Ro @ (env.p_bel[i] - env.p_obs[i])[..., None])[..., 0][:, 0:2] * 1e3  # the believed plug [mm]
        reprobe, nxt, straight, search = then == 1, then == 2, then == 3, then == 4
        # Re-probe here: probe phase, untouched (the search's descent brings it down again).
        ph = env.s_phase[i].clone()
        ph[reprobe] = 0
        # Next spiral point (the env's own "stuck" move), or resume the spiral after a false sink, from where the
        # plug is believed to be (the search's open-loop offset drifts with the policy's own lateral moves).
        adv = nxt | search
        k = env.s_k[i] + adv.long()
        over = adv & (k > env.cfg.search_max)
        ph[adv & ~over] = 2
        ph[over] = 3
        ph[straight] = 3
        env.s_k[i] = torch.where(adv, k.clamp(max=env.cfg.search_max), env.s_k[i])
        env.s_off[i] = torch.where((adv | reprobe)[:, None], off, env.s_off[i])
        env.s_phase[i] = ph
        env.s_contact[i] = 0
        env.s_cnt[i] = 0
        env.s_touched[i] = torch.where(reprobe | adv, torch.zeros_like(reprobe), env.s_touched[i])
        tk = then == 5
        if tk.any():
            j = i[tk]
            self.take[j] = True
            self.n_take[j] += 1
            self._travel(j)

    def _travel(self, i):
        """Start travelling to the lowest-index unvisited spiral point (none left: hand back to D2)."""
        env = self.env
        free = ~self.visited[i]
        has = free.any(1)
        j = torch.argmax(free.long(), 1)
        self.trav_j[i] = j
        self.trav[i] = has
        self.trav_cnt[i] = 0
        env.s_phase[i] = 3  # the search adds nothing while travelling (or for good, when all are visited)
        self.take[i[~has]] = False


def end_state(env, outcome):
    """0 seated, 1 slip, 2 void, 3 face, 4 inside the opening, 5 off the plate (panel)."""
    tip = (env.p_true - env.R_true[:, :, 2] * TIP_DEPTH * 1e-3) * 1e3
    st = torch.full_like(outcome, 5)
    inside = (tip[:, 0].abs() < 6.6) & ((tip[:, 1] - PLUG_DY).abs() < 3.0)
    st[inside] = 4
    st[tip[:, 2] > SHELL_TOP_Z] = 3
    st[outcome == 1] = 0
    st[outcome == 2] = 1
    st[outcome == 3] = 2
    return st


def run_variant(env, policy, v, seed, name, rng_state, log_every=100):
    n, dev = env.num_envs, env.device
    torch.set_rng_state(rng_state[0])
    torch.cuda.set_rng_state(rng_state[1])
    if not hasattr(env, "_search_force0"):
        env._search_force0 = env.cfg.search_force
    env.cfg.search_force = v["search_force"] or env._search_force0
    rec = StallRecovery(env, v, seed) if (v["d1"] or v["d2"]) else None
    t0 = time.time()
    ids = torch.arange(n, device=dev)
    with torch.inference_mode():
        env._reset(ids)
        env._read()
        env._obs = env._observe(reset_ids=ids)
        obs = env.get_observations()
        policy.reset()
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.zeros(n, dtype=torch.long, device=dev)  # 0 running/timeout, 1 seated, 2 failed (slip), 3 void
        t_seat = torch.full((n,), -1.0, device=dev)
        # Diagnostics from the TRUE state (analysis only, never used by the controller): the closest a probe in
        # contact came to the opening's centre [mm], the true tilt then [deg], and how many probing steps were within
        # 0.75 mm of it (over the opening, it did not go in).
        near_d = torch.full((n,), math.inf, device=dev)
        near_tilt = torch.zeros(n, device=dev)
        near_steps = torch.zeros(n, dtype=torch.long, device=dev)
        steps = env.max_episode_length - 1
        for t in range(steps):
            act = policy(obs)  # every step: the GRU sees its own observations
            if rec is not None:
                act = rec.action(act)
            obs, _, dones, _ = env.step(act)
            seated = env.plug_state()[3]
            live = ~ended
            new_seat = live & seated & (t_seat < 0)
            t_seat[new_seat] = (t + 1) * env.step_dt
            fail = live & dones & ~env.voided & (env.episode_length_buf == 0) & (t + 1 < steps)
            void = live & env.voided
            outcome[fail] = 2
            outcome[void] = 3
            ended |= fail | void
            if rec is not None:
                rec.update(~ended)
            tip = (env.p_true - env.R_true[:, :, 2] * TIP_DEPTH * 1e-3) * 1e3
            dist = torch.hypot(tip[:, 0], tip[:, 1] - PLUG_DY)
            probing = live & (env.s_phase == 0) & env.s_touched & ~seated
            closer = probing & (dist < near_d)
            near_d = torch.where(closer, dist, near_d)
            near_tilt = torch.where(closer, torch.rad2deg(torch.acos(env.R_true[:, 2, 2].clamp(-1, 1))), near_tilt)
            near_steps += (probing & (dist < 0.75)).long()
            if t % log_every == 0:
                extra = (f", D1 {float((rec.n_d1 > 0).float().mean()):.2f}, D2 {float((rec.n_d2 > 0).float().mean()):.2f}"
                         if rec is not None else "")
                print(f"  [{name}] step {t}/{steps}: seated {float((seated & ~ended).float().mean()):.3f}{extra} "
                      f"({time.time() - t0:.0f} s)", flush=True)
        seated = env.plug_state()[3]
        outcome[~ended & seated] = 1
        st = end_state(env, outcome)
    o, s = outcome.cpu().numpy(), st.cpu().numpy()
    p = float((o == 1).mean())
    res = dict(variant=name, params=v, n=n, seed=seed, seated=round(p, 4), failed_slip=round(float((o == 2).mean()), 4),
               voided=round(float((o == 3).mean()), 4), se=round(math.sqrt(p * (1 - p) / n), 4),
               end_state={k: round(float((s == j).mean()), 4) for j, k in enumerate(END_STATES)},
               time_to_seat_median_s=round(float(t_seat[t_seat > 0].median()), 2) if (t_seat > 0).any() else None,
               wall_s=round(time.time() - t0, 1))
    arrays = dict(outcome=o, state=s, t_seat=t_seat.cpu().numpy(), s_k=env.s_k.cpu().numpy(),
                  s_phase=env.s_phase.cpu().numpy(), near_d=near_d.cpu().numpy(), near_tilt=near_tilt.cpu().numpy(),
                  near_steps=near_steps.cpu().numpy())
    if rec is not None:
        res["recoveries"] = dict(
            worlds_d1=round(float((rec.n_d1 > 0).float().mean()), 4), worlds_d2=round(float((rec.n_d2 > 0).float().mean()), 4),
            d1_mean=round(float(rec.n_d1.float().mean()), 2), d2_mean=round(float(rec.n_d2.float().mean()), 2),
            then_counts=dict(zip(["-", "reprobe", "next", "straight", "search", "takeover"], rec.n_then.sum(0).tolist())),
            worlds_takeover=round(float((rec.n_take > 0).float().mean()), 4),
            visited_points_median=float(rec.visited.sum(1).float().median()))
        arrays.update(n_d1=rec.n_d1.cpu().numpy(), n_d2=rec.n_d2.cpu().numpy(), t_first=rec.t_first.cpu().numpy(),
                      n_then=rec.n_then.cpu().numpy(), n_take=rec.n_take.cpu().numpy(),
                      visited=rec.visited.sum(1).cpu().numpy())
    return res, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="none,full", help=f"comma list of {list(VARIANTS)} (name:k=v,... overrides)")
    ap.add_argument("--checkpoint", default=D2)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--episode_s", type=float, default=None, help="default: the run's (40 s)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    specs = a.variants.split(";") if ";" in a.variants else a.variants.split(",")
    torch.zeros(1, device="cuda:0")  # CUDA first, before any large host allocation
    torch.manual_seed(a.seed)
    cfg_env = json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "config.json")))["env"]
    cfg = build_cfg(cfg_env, a.num_envs)
    cfg = dataclasses.replace(cfg, episode_s=a.episode_s or cfg.episode_s)
    env = UsbCableEnv(cfg)
    env.cfg.noise_scale = a.scale
    from newton_usb_eval import load
    policy = load(env, a.checkpoint)
    rng_state = (torch.get_rng_state(), torch.cuda.get_rng_state())
    os.makedirs(a.out, exist_ok=True)
    seen = {}
    for spec in specs:
        name = spec.replace(":", "_").replace("=", "").replace(",", "_")
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:  # a repeat (e.g. none twice: the simulation's run-to-run spread)
            name = f"{name}_rep{seen[name]}"
        res, arrays = run_variant(env, policy, parse_variant(spec), a.seed, name, rng_state)
        res.update(scale=a.scale, episode_s=env.cfg.episode_s, checkpoint=os.path.abspath(a.checkpoint))
        print(json.dumps(res, indent=1), flush=True)
        stem = os.path.join(a.out, f"stall_{name}_n{a.num_envs}_s{a.seed}{a.tag}")
        json.dump(res, open(stem + ".json", "w"), indent=1)
        np.savez(stem + ".npz", **arrays)
        print(f"-> {stem}.json", flush=True)


if __name__ == "__main__":
    main()
