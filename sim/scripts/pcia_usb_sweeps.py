"""Simulated contact sweeps of the cable-held USB-A insertion: the reference contact manifold of PCIA-CAD
(RCIM paper, Sec. 5.3), sampled in the Newton cable env instead of a quasi-static penalty model.

The paper's sweeps execute the assembly trajectory under a pose error drawn within the initial uncertainty, with
smooth exploration noise, a share of them with the error cut partway (a pose update), and record what the robot
would log. Here the assembly trajectory is the straight insertion along the believed socket axis, executed by the
env's own base push and peck search (`--mode scripted`; the policy's residual is the exploration noise), or by a
trained policy (`--mode policy`, e.g. D2) to cover the states the learned controller reaches.

Per step and world (rows; dropped: the step a world's episode ends, voided worlds):
    pose        (6) the TRUE plug in the TRUE socket frame: position [mm], rotation vector [deg]; 0 = seated
    wrench      (6) the contact wrench on the plug from the receptacle and panel (pcia.contact), PLUG frame,
                    torque about the plug's origin [N, N m]
    hand_wrench (6) the arm spring's wrench (what the iiwa would report), HAND frame, about the fingertip point
    hand_pose   (6) the hand in the socket frame [mm, deg]
    meas_pose   (6) the plug as the in-hand camera measures it (true plug x the episode's bias D), socket frame
    ncon, cable_f, phase (peck search), seated, engaged, world, ep, t
Per episode (world, ep): the believed socket (p_obs [mm], R_obs [deg]) and the bias D, the env's error vector,
EI, pad mu, grip, detent, exploration amplitude, the pose update (step, shrink factor), seated at the end.

    ./run_usb.sh python scripts/pcia_usb_sweeps.py --mode scripted --batches 2
    ./run_usb.sh python scripts/pcia_usb_sweeps.py --mode policy --checkpoint <D2>/model_1400.pt
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time

from cable_assembly_sim.newton_usb_cable.env import CableEnvCfg, UsbCableEnv  # first: configures newton

import numpy as np
import torch

from cable_assembly_sim.newton_usb.env import rot_to_rotvec, rotvec_to_rot
from cable_assembly_sim.pcia.contact import PlugContactWrench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_usb_cable_failures import build_cfg  # noqa: E402

D2 = "/media/rp/Elements1/abhay_ws/cable-assembly/logs/rsl_rl/usb_cable_newton/2026-11-17_15-03-14/model_1400.pt"
OUT = "/media/rp/Elements1/abhay_ws/cable-assembly/pcia/usb_sweeps"
NOISE_SIGMA = (1.0, 1.0, 0.5, 2.0, 2.0, 2.0)
"""Exploration offset std at amplitude 1 [mm, mm, mm, deg, deg, deg], observed socket frame (as the paper's n(p))."""
KNOT = 10
"""Steps between the noise's knots (0.5 s), linear in between."""


def pose6(R, p):
    return torch.cat((p * 1e3, torch.rad2deg(rot_to_rotvec(R))), -1)


def set_socket_estimate(env, ids, R_new, p_new):
    """Replace worlds' socket estimate mid-episode, as env._tap_solve does: the plug's orientation target turns with
    it, and the peck search restarts from the new centre."""
    Ro = env.R_obs[ids]
    env.R_tgt[ids] = R_new @ (Ro.mT @ env.R_tgt[ids])
    env.R_obs[ids], env.p_obs[ids] = R_new, p_new
    if hasattr(env, "s_phase"):
        xy = (R_new.mT @ (env.p_tgt[ids] - p_new)[..., None])[..., 0][:, 0:2]
        env.s_off[ids] = xy * 1e3
        env.s_k[ids] = 0
        env.s_phase[ids] = 2
        env.s_contact[ids] = 0
        env.s_touched[ids] = False


class Noise:
    """Smooth exploration offsets per world, returned as the residual action that realises their change."""

    def __init__(self, env, share, gen):
        n, dev = env.num_envs, env.device
        self.env, self.share, self.gen = env, share, gen
        self.sig = torch.tensor(NOISE_SIGMA, device=dev)
        self.amp = torch.zeros(n, device=dev)
        self.k0 = torch.zeros(n, 6, device=dev)
        self.k1 = torch.zeros(n, 6, device=dev)
        self.prev = torch.zeros(n, 6, device=dev)
        cfg = env.cfg
        self.unit = torch.tensor([cfg.pos_scale * 1e3] * 3 + [cfg.rot_scale_deg] * 3, device=dev)

    def reset(self, ids):
        k, dev = len(ids), self.env.device
        on = torch.rand(k, device=dev, generator=self.gen) < self.share
        self.amp[ids] = torch.where(on, torch.rand(k, device=dev, generator=self.gen), torch.zeros(k, device=dev))
        self.k0[ids] = 0.0
        self.k1[ids] = torch.randn(k, 6, device=dev, generator=self.gen) * self.sig * self.amp[ids, None]
        self.prev[ids] = 0.0

    def __call__(self, t_ep):
        """t_ep (n,) the step in each world's episode."""
        ph = (t_ep % KNOT).float() / KNOT
        new = (t_ep % KNOT) == 0
        if new.any():
            self.k0[new] = self.k1[new]
            self.k1[new] = torch.randn(int(new.sum()), 6, device=self.env.device, generator=self.gen) \
                * self.sig * self.amp[new, None]
        o = self.k0 + (self.k1 - self.k0) * ph[:, None]
        a = (o - self.prev) / self.unit
        self.prev = o
        return a.clamp(-1.0, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("scripted", "policy"), required=True)
    p.add_argument("--checkpoint", default=D2, help="its config.json sets the env; --mode policy runs its actor")
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--episode_s", type=float, default=None)
    p.add_argument("--scale", type=float, default=1.0, help="pose-error scale (1: full)")
    p.add_argument("--noise_share", type=float, default=0.7, help="scripted: worlds with exploration noise")
    p.add_argument("--update_share", type=float, default=0.3, help="scripted: worlds whose estimate improves partway")
    p.add_argument("--update_shrink", type=float, default=0.3, help="the improved error: U(0, this) x the error")
    p.add_argument("--tap", action="store_true", help="run env.tap_localize (its +-30 mm bounds) before the pecks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    cfg_env = json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "config.json")))["env"]
    cfg = build_cfg(cfg_env, a.num_envs)
    if a.episode_s:
        cfg = dataclasses.replace(cfg, episode_s=a.episode_s)
    if a.tap:
        cfg = dataclasses.replace(cfg, tap_localize=True, pos_bounds=CableEnvCfg().pos_bounds)
    env = UsbCableEnv(cfg)
    env.cfg.noise_scale = a.scale
    n, dev = env.num_envs, env.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 1)
    cw = PlugContactWrench(env)
    policy = None
    if a.mode == "policy":
        from newton_usb_eval import load
        policy = load(env, a.checkpoint)
    noise = Noise(env, a.noise_share if a.mode == "scripted" else 0.0, gen)
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or a.mode
    steps = env.max_episode_length - 1
    print(f"[sweeps] {a.mode}: {n} worlds x {steps} steps x {a.batches} batches, scale {a.scale}, "
          f"episode {cfg.episode_s} s -> {a.out}", flush=True)

    for b in range(a.batches):
        t0 = time.time()
        ids = torch.arange(n, device=dev)
        with torch.inference_mode():  # the env's tensors were last written in inference mode
            env._reset(ids)
            env._read()
            env._obs = env._observe(reset_ids=ids)
            obs = env.get_observations()
        if policy is not None:
            policy.reset()
        ep = torch.zeros(n, dtype=torch.long, device=dev)
        t_ep = torch.zeros(n, dtype=torch.long, device=dev)
        episodes = []

        def capture(ids_):
            """The episode table's row for worlds just reset (their new episode)."""
            k = len(ids_)
            upd = torch.rand(k, device=dev, generator=gen) < (a.update_share if a.mode == "scripted" else 0.0)
            t_upd = (torch.rand(k, device=dev, generator=gen) * 0.3 + 0.3) * steps
            shrink = torch.rand(k, device=dev, generator=gen) * a.update_shrink
            noise.reset(ids_)
            return dict(world=ids_.clone(), ep=ep[ids_].clone(), obs=pose6(env.R_obs[ids_], env.p_obs[ids_]),
                        D=pose6(env.R_D[ids_], env.p_D[ids_]), err=env.err[ids_].clone(), EI=env.EI[ids_].clone(),
                        pad_mu=env.pad_mu[ids_].clone(), grip=env.grip[ids_].clone(), detent=env.detent_f[ids_].clone(),
                        mu=env.mu[ids_].clone(), amp=noise.amp[ids_].clone(),
                        t_upd=torch.where(upd, t_upd.long(), torch.full_like(t_upd, -1).long()), shrink=shrink)

        with torch.inference_mode():
            episodes.append(capture(ids))
            t_upd = torch.full((n,), -1, dtype=torch.long, device=dev)
            shrink = torch.zeros(n, device=dev)
            t_upd[episodes[-1]["world"]], shrink[episodes[-1]["world"]] = episodes[-1]["t_upd"], episodes[-1]["shrink"]
        obs_after = {}  # (world, ep) -> the estimate after its update
        rows = []
        with torch.inference_mode():
            for t in range(steps):
                # The pose update: the estimate's error cut to `shrink` of itself, toward the true socket (identity).
                due = t_ep == t_upd
                if due.any():
                    i = due.nonzero(as_tuple=False).squeeze(-1)
                    s = shrink[i]
                    R_new = rotvec_to_rot(rot_to_rotvec(env.R_obs[i]) * s[:, None])
                    p_new = env.p_obs[i] * s[:, None]
                    set_socket_estimate(env, i, R_new, p_new)
                    for w_, e_, o_ in zip(i.tolist(), ep[i].tolist(), pose6(R_new, p_new).cpu()):
                        obs_after[(w_, e_)] = (t, o_)
                act = policy(obs) if policy is not None else torch.zeros(n, 6, device=dev)
                act = (act + noise(t_ep)).clamp(-1.0, 1.0)
                obs, _, dones, _ = env.step(act)
                F, tau, cnt, cab = cw()
                Rt = env.R_true.mT
                wrench = torch.cat(((Rt @ F[..., None])[..., 0], (Rt @ tau[..., None])[..., 0]), -1)
                hw = env._wrench()
                RX = env.R_X.mT
                hand_wrench = torch.cat(((RX @ hw[:, 0:3, None])[..., 0], (RX @ hw[:, 3:6, None])[..., 0]), -1)
                R_m = env.R_true @ env.R_D
                p_m = env.p_true + (env.R_true @ env.p_D[..., None])[..., 0]
                h, r, tilt, seated, engaged = env.plug_state()
                keep = ~dones & ~env.voided
                phase = env.s_phase.float() if hasattr(env, "s_phase") else torch.zeros(n, device=dev)
                tapping = ((env.t_phase < 4).float() if (a.tap and hasattr(env, "t_phase"))
                           else torch.zeros(n, device=dev))
                rows.append(torch.cat((pose6(env.R_true, env.p_true), wrench, hand_wrench, pose6(env.R_X, env.p_X),
                                       pose6(R_m, p_m), pose6(env.R_obs, env.p_obs), tapping[:, None],
                                       cnt[:, None], cab[:, None], phase[:, None],
                                       seated[:, None].float(), engaged[:, None].float(),
                                       torch.arange(n, device=dev)[:, None].float(), ep[:, None].float(),
                                       t_ep[:, None].float() + 1, keep[:, None].float()), -1))
                t_ep += 1
                if dones.any():
                    d = dones.nonzero(as_tuple=False).squeeze(-1)
                    ep[d] += 1
                    t_ep[d] = 0
                    episodes.append(capture(d))
                    t_upd[d], shrink[d] = episodes[-1]["t_upd"], episodes[-1]["shrink"]
                    if policy is not None and policy.h is not None:
                        h_ = policy.h if not isinstance(policy.h, tuple) else policy.h[0]
                        h_[:, d] = 0.0
                if t % 100 == 0:
                    print(f"  batch {b} step {t}/{steps}: contact rows {(cnt > 0).float().mean():.2f}, "
                          f"seated {seated.float().mean():.2f} ({time.time() - t0:.0f} s)", flush=True)
            h, r, tilt, seated, engaged = env.plug_state()
            final_seated = seated.clone()

        X = torch.stack(rows, 0).flatten(0, 1)
        X = X[X[:, -1] > 0.5][:, :-1].cpu().numpy().astype(np.float32)
        cols = (["x", "y", "z", "a", "b", "c"] + [f"w{i}" for i in "xyz"] + [f"t{i}" for i in "xyz"]
                + [f"hw{i}" for i in "xyz"] + [f"ht{i}" for i in "xyz"] + [f"hand_{i}" for i in "xyzabc"]
                + [f"meas_{i}" for i in "xyzabc"] + [f"est_{i}" for i in "xyzabc"] + ["tapping"]
                + ["ncon", "cable_f", "phase", "seated", "engaged", "world", "ep", "t"])
        E = {k: torch.cat([e[k] for e in episodes]).cpu().numpy() for k in episodes[0]}
        # The last episode of each world ran to the end: seated there; earlier ones ended early (failed).
        last = np.zeros(len(E["world"]), bool)
        key = E["world"] * 100000 + E["ep"]
        for w_ in range(n):
            m = E["world"] == w_
            last[np.flatnonzero(m)[np.argmax(E["ep"][m])]] = True
        fs = final_seated.cpu().numpy()
        E["seated_end"] = np.where(last, fs[E["world"]], False)
        E["obs_after"] = np.full((len(key), 6), np.nan, np.float32)
        E["t_after"] = np.full(len(key), -1)
        lookup = {k: i for i, k in enumerate(key.tolist())}
        for (w_, e_), (t_, o_) in obs_after.items():
            j = lookup.get(w_ * 100000 + e_)
            if j is not None:
                E["obs_after"][j], E["t_after"][j] = o_.numpy(), t_
        path = os.path.join(a.out, f"{tag}_s{a.seed}_b{b}.npz")
        # The external drive is NTFS over fuse: zipfile's many small writes crawl there. Write locally, then copy.
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, os.path.basename(path))
            np.savez(tmp, rows=X, cols=np.array(cols), step_dt=env.step_dt, scale=a.scale,
                     **{f"ep_{k}": v for k, v in E.items()})
            shutil.copyfile(tmp, path)
        con = (np.linalg.norm(X[:, 6:9], axis=1) > 0.75).mean()
        print(f"[sweeps] batch {b}: {len(X)} rows ({con:.2f} with |F| > 0.75 N), {len(E['world'])} episodes, "
              f"seated at the end {E['seated_end'][last].mean():.3f} ({time.time() - t0:.0f} s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
