"""UNTESTED: the BNC CAD (McMaster STEP files) is not on the workstation; see docs/pcia_cable_handoff.md item 8.

Simulated contact sweeps of this repo's BNC insertion (newton_bnc: the McMaster plug, its collar turning on the body,
the 4441N11 socket), the reference contact manifold of PCIA-CAD (RCIM paper Sec. 5.3). This BNC differs from the
paper's: the plug is held at its strain relief (an in-hand error), the collar turns freely on the body and finds the
bayonet pins under the env's push-and-twist base controller (base_push 0.6, base_yaw 0.8: the sim README's recipe).

As scripts/pcia_usb_sweeps.py: the believed socket off by an error within the bounds (full scale), smooth exploration
noise as the residual action, a share of episodes with the error cut partway (a pose update). Per step and world:
    pose        (6) the TRUE plug in the TRUE socket frame [mm, deg rotation vector]; 0 = seated
    wrench      (6) the contact wrench on the plug and its collar from the socket, PLUG frame, about the plug origin
    hand_wrench (6) the arm spring's wrench (what the iiwa reports), D6 frame
    bel_pose    (6) the plug where the robot believes it is (forward kinematics + the believed grasp)
    collar_mis [deg] (the collar's angle off its slot entries), slide [mm], ncon, seated, engaged, world, ep, t

    ./run_usb.sh python scripts/pcia_bnc_sweeps.py --batches 2
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
import time

from cable_assembly_sim.newton_bnc.env import BncNewtonEnv, EnvCfg  # first: configures newton

import numpy as np
import torch

from cable_assembly_sim.newton_bnc.env import rot_to_rotvec, rotvec_to_rot
from cable_assembly_sim.pcia.contact import PlugContactWrench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcia_usb_sweeps import Noise, pose6  # noqa: E402

OUT = "/media/rp/Elements1/abhay_ws/cable-assembly/pcia/bnc_sweeps"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--episode_s", type=float, default=14.0)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--noise_share", type=float, default=0.7)
    p.add_argument("--noise_amp", type=float, default=0.5, help="x the USB sweeps' exploration offsets")
    p.add_argument("--update_share", type=float, default=0.3)
    p.add_argument("--update_shrink", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT)
    p.add_argument("--tag", default="bnc")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    cfg = EnvCfg(num_envs=a.num_envs, episode_s=a.episode_s, base_yaw=0.8, base_push=0.6, max_torque=1.0,
                 max_force=30.0)
    env = BncNewtonEnv(cfg)
    env.cfg.noise_scale = a.scale
    n, dev = env.num_envs, env.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 1)
    cw = PlugContactWrench(env, held_bodies=(env.bm.plug_body, env.bm.collar_body))
    noise = Noise(env, a.noise_share, gen)
    noise.sig = noise.sig * a.noise_amp
    os.makedirs(a.out, exist_ok=True)
    steps = env.max_episode_length - 1
    print(f"[bnc sweeps] {n} worlds x {steps} steps x {a.batches} batches, scale {a.scale} -> {a.out}", flush=True)
    for b in range(a.batches):
        t0 = time.time()
        rows, episodes = [], []
        with torch.inference_mode():
            ids = torch.arange(n, device=dev)
            env._reset(ids)
            env._read()
            env._obs = env._observe(reset_ids=ids)
            ep = torch.zeros(n, dtype=torch.long, device=dev)
            t_ep = torch.zeros(n, dtype=torch.long, device=dev)
            t_upd = torch.full((n,), -1, dtype=torch.long, device=dev)
            shrink = torch.zeros(n, device=dev)

            def capture(ids_):
                k = len(ids_)
                upd = torch.rand(k, device=dev, generator=gen) < a.update_share
                tu = ((torch.rand(k, device=dev, generator=gen) * 0.3 + 0.3) * steps).long()
                t_upd[ids_] = torch.where(upd, tu, torch.full_like(tu, -1))
                shrink[ids_] = torch.rand(k, device=dev, generator=gen) * a.update_shrink
                noise.reset(ids_)
                episodes.append(dict(world=ids_.clone(), ep=ep[ids_].clone(), obs=pose6(env.R_obs[ids_], env.p_obs[ids_]),
                                     E=pose6(env.R_E[ids_], env.p_E[ids_]), err=env.err[ids_].clone(),
                                     mu=env.mu[ids_].clone(), amp=noise.amp[ids_].clone(), t_upd=t_upd[ids_].clone(),
                                     shrink=shrink[ids_].clone()))

            capture(ids)
            for t in range(steps):
                due = t_ep == t_upd
                if due.any():
                    i = due.nonzero(as_tuple=False).squeeze(-1)
                    R_new = rotvec_to_rot(rot_to_rotvec(env.R_obs[i]) * shrink[i, None])
                    p_new = env.p_obs[i] * shrink[i, None]
                    env.R_tgt[i] = R_new @ (env.R_obs[i].mT @ env.R_tgt[i])
                    env.p_tgt[i] = p_new + (R_new @ (env.R_obs[i].mT @ (env.p_tgt[i] - env.p_obs[i])[..., None]))[..., 0]
                    env.R_obs[i], env.p_obs[i] = R_new, p_new
                act = noise(t_ep)
                _, _, dones, _ = env.step(act)
                F, tau, cnt, _ = cw()
                Rt = env.R_true.mT
                wrench = torch.cat(((Rt @ F[..., None])[..., 0], (Rt @ tau[..., None])[..., 0]), -1)
                hw = env._wrench()
                RX = env.R_X.mT
                hand_wrench = torch.cat(((RX @ hw[:, 0:3, None])[..., 0], (RX @ hw[:, 3:6, None])[..., 0]), -1)
                h, r, tilt, seated, engaged = env.plug_state()
                keep = ~dones & ~env.voided
                rows.append(torch.cat((pose6(env.R_true, env.p_true), wrench, hand_wrench, pose6(env.R_bel, env.p_bel),
                                       torch.rad2deg(env.collar_mis())[:, None], env.slide[:, None] * 1e3,
                                       cnt[:, None], seated[:, None].float(), engaged[:, None].float(),
                                       torch.arange(n, device=dev)[:, None].float(), ep[:, None].float(),
                                       t_ep[:, None].float() + 1, keep[:, None].float()), -1))
                t_ep += 1
                if dones.any():
                    d = dones.nonzero(as_tuple=False).squeeze(-1)
                    ep[d] += 1
                    t_ep[d] = 0
                    capture(d)
                if t % 50 == 0:
                    print(f"  batch {b} step {t}/{steps}: contact {(cnt > 0).float().mean():.2f}, seated "
                          f"{seated.float().mean():.2f} ({time.time() - t0:.0f} s)", flush=True)
            final_seated = env.plug_state()[3].clone()
        X = torch.stack(rows, 0).flatten(0, 1)
        X = X[X[:, -1] > 0.5][:, :-1].cpu().numpy().astype(np.float32)
        cols = (["x", "y", "z", "a", "b", "c"] + [f"w{i}" for i in "xyz"] + [f"t{i}" for i in "xyz"]
                + [f"hw{i}" for i in "xyz"] + [f"ht{i}" for i in "xyz"] + [f"bel_{i}" for i in "xyzabc"]
                + ["collar_mis", "slide", "ncon", "seated", "engaged", "world", "ep", "t"])
        E = {k: torch.cat([e[k] for e in episodes]).cpu().numpy() for k in episodes[0]}
        last = np.zeros(len(E["world"]), bool)
        for w_ in range(n):
            m = np.flatnonzero(E["world"] == w_)
            last[m[np.argmax(E["ep"][m])]] = True
        E["seated_end"] = np.where(last, final_seated.cpu().numpy()[E["world"]], False)
        path = os.path.join(a.out, f"{a.tag}_s{a.seed}_b{b}.npz")
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, os.path.basename(path))
            np.savez(tmp, rows=X, cols=np.array(cols), step_dt=env.step_dt, scale=a.scale,
                     **{f"ep_{k}": v for k, v in E.items()})
            shutil.copyfile(tmp, path)
        con = (np.linalg.norm(X[:, 6:9], axis=1) > 1.0).mean()
        print(f"[bnc sweeps] batch {b}: {len(X)} rows ({con:.2f} with |F| > 1 N), {len(E['world'])} episodes, "
              f"seated at the end {E['seated_end'][last].mean():.3f} ({time.time() - t0:.0f} s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
