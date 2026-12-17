"""Trace the active-tapping worlds that SEAT and then LOSE it (open bug, docs/pcia_cable_handoff.md, item 2): 108 of
1024 worlds of the v4 run (logs/pcia/active/v4_1024/) seated at a median 25 s and were unseated by the end (79), or
voided (18) or slipped (11). Runs pcia_usb_active.py's controller (peck search) and logs, per step and world: seated,
the tapper's phase (0 off, 1 descend, 2 dwell, 3 lift, 4 move), the hand-over's phase (0 off, 1 lift, 2 travel), the
peck search's s_phase (0 probe, 1 lift, 2 move, 3 done) and probe index, the tip's true height, the push (the arm
spring's force along the observed socket axis) and voided; then prints the steps around each loss.

Suspects: the peck search's "stuck" rule (a plug that enters cleanly first touches the floor, so it never "sinks" 1 mm
from that touch; it pushes > 4 N, is judged stuck, and lifted out), or a tap descent that seats without being read
as "in the opening".

    scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_trace_unseat.py [--num_envs 128] [--episode_s 60]
"""

import argparse
import dataclasses
import json
import os
import sys

from cable_assembly_sim.newton_usb_cable.env import CableEnvCfg, UsbCableEnv  # first: configures newton

import torch

from cable_assembly_sim.newton_usb.model import TIP_DEPTH
from cable_assembly_sim.pcia.active import HeightMap, TapFilter
from cable_assembly_sim.pcia.contact import PlugContactWrench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_usb_cable_failures import build_cfg  # noqa: E402
from pcia_usb_active import ActiveTapper  # noqa: E402
from pcia_usb_online import LiftHandoff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="logs/pcia/d2/model_1400.pt", help="its config.json sets the env")
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--episode_s", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--show", type=int, default=6, help="lost worlds to print")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    n = a.num_envs
    cfg = build_cfg(json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "config.json")))["env"], n)
    cfg = dataclasses.replace(cfg, episode_s=a.episode_s, tap_localize=False, pos_bounds=CableEnvCfg().pos_bounds)
    env = UsbCableEnv(cfg)
    env.cfg.noise_scale = 1.0
    dev = env.device
    cw = PlugContactWrench(env)
    tf = TapFilter(HeightMap(dev), n, seed=a.seed)
    ho = LiftHandoff(env)
    tp = ActiveTapper(env, tf, ho, seed=a.seed)
    ids = torch.arange(n, device=dev)
    log = []
    with torch.inference_mode():
        env._reset(ids)
        env._read()
        env._obs = env._observe(reset_ids=ids)
        if not hasattr(env, "s_phase"):
            env._search_init()
        tp.reset(ids)
        for t in range(env.max_episode_length - 1):
            act = ho.action(tp.action(torch.zeros(n, 6, device=dev)))
            env.step(act)
            F, _, _, _ = cw()
            tp.tick(F, (t + 1) * env.step_dt)
            ho.tick()
            tip = env.p_true - env.R_true[:, :, 2] * TIP_DEPTH
            push = -(env.R_obs.mT @ env._wrench()[:, 0:3, None])[..., 0][:, 2]
            log.append(torch.stack((env.plug_state()[3].float(), tp.phase.float(), ho.phase.float(), env.s_phase.float(),
                                    env.s_k.float(), tip[:, 2] * 1e3, push, env.voided.float()), -1).cpu())
    L = torch.stack(log)  # (T, n, 8)
    seat = L[:, :, 0] > 0.5
    ever, end = seat.any(0), seat[-1]
    lost = (ever & ~end).nonzero().squeeze(-1).tolist()
    print(f"ever seated {ever.float().mean():.3f}, seated at the end {end.float().mean():.3f}, lost {len(lost)}")
    dt = env.step_dt
    for w in lost[: a.show]:
        t0 = int(seat[:, w].float().argmax())
        t1 = t0 + int((~seat[t0:, w]).float().argmax())
        print(f"== world {w}: seated at {t0 * dt:.1f} s, unseated at {t1 * dt:.1f} s")
        for t in range(max(0, t1 - 12), min(len(L), t1 + 6), 2):
            r = L[t, w]
            print(f"  t {t * dt:5.2f} seated {int(r[0])} tap {int(r[1])} handoff {int(r[2])} s_phase {int(r[3])} "
                  f"s_k {int(r[4])} tip z {r[5]:6.2f} push {r[6]:5.2f} void {int(r[7])}")


if __name__ == "__main__":
    main()
