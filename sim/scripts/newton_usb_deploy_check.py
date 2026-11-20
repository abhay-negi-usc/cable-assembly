"""The robot's USB policy code (cable_assembly/skills/rl_usb_insertion.py) against the sim env it was trained in.

    ./run_usb.sh python scripts/newton_usb_deploy_check.py parity --variant D2 [--worlds 64] [--scale 1.0]
    ./run_usb.sh python scripts/newton_usb_deploy_check.py eval   --variant D2 [--worlds 256] [--scale 0.6] \
        [--in_hand frozen] [--wrench_noise 1.0 0.05] [--wrench_bias 1.0 0.05] [--wrench_torque zero] [--delay 1]

PARITY: the env steps with the torch actor (as training's evaluation does), and alongside it every world has the
robot's UsbTaskSpace and numpy actor (the exported .npz, configs/policies/usb_<V>.npz) fed the same state: the
believed plug, the observed socket, the hand, the measured plug in the hand, the wrench the env measured. Reported:
the largest difference in the observation, the action, the target (mm, deg), and peck-search phase mismatches.
Delay is off (the env's action_delay would hold an action the robot code does not).

EVAL: the ROBOT's code drives the sim -- the numpy actor on the numpy observation, computed with the bench's
conditions instead of the sim's:
    --in_hand frozen          the plug in the hand held at its estimate from the start (no live in-hand camera)
    --wrench_noise F T        per-step noise [N, N m] on the wrench the actor and the search read (the true spring's)
    --wrench_bias F T         per-episode bias half-width [N, N m]
    --wrench_torque zero      the torque inputs zeroed
    --delay N                 the action held N steps (the controller's latency)
The env runs the same clamps and search (its own copy; parity says they agree). Reported: seated at the end (the true
plug), the end states, and the SEATED DETECTOR's calibration (rl_usb_insertion.SeatDetector over a grid of
advance thresholds, hold 0.5 s): declared and truly seated, declared but not, never declared but seated.
"""

import argparse
import dataclasses
import json
import os
import sys

from cable_assembly_sim.newton_usb_cable.variants import CHECKPOINT_DIR, VARIANTS, env_classes, make_cfg  # first

import glob

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # the app (cable_assembly)

from cable_assembly.skills import rl_usb_insertion as RU  # noqa: E402


def T(R, p):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, p
    return out


def state(env, i):
    """World i's frames as the robot code takes them (float64)."""
    g = lambda t: t[i].detach().double().cpu().numpy()  # noqa: E731
    S = T(g(env.R_obs), g(env.p_obs))
    P = T(g(env.R_bel), g(env.p_bel))
    P_X = T(g(env.R_E), env.G_p.double().cpu().numpy() + g(env.p_E))  # X = P_bel . G . E (G = 0 for the cable env)
    X = T(g(env.R_X), g(env.p_X))
    if hasattr(env, "R_D"):  # the plug measured in the hand (newton_usb_cable _observe_poses)
        R_hp = g(env.R_X).T @ g(env.R_true)
        p_hp = g(env.R_X).T @ (g(env.p_true) - g(env.p_X))
        M = T(R_hp @ g(env.R_D), p_hp + R_hp @ g(env.p_D))
    else:
        M = None
    w_true = g(env._wrench())
    return S, P, P_X, X, M, w_true


def obs_wrench(env, ts, obs_i, S, X):
    """The wrench the env's actor observation carries (noisy, biased), back in the world's axes at X."""
    if ts.mode == "poses":
        if not ts.obs_wrench:
            return None
        w = obs_i[-6:]
        return np.concatenate([X[:3, :3] @ (w[:3] * 5.0), X[:3, :3] @ (w[3:] * 0.03)])
    H = ts.hist_n
    fr = obs_i[(H - 1) * 15:H * 15]
    return np.concatenate([S[:3, :3] @ (fr[9:12] * 10.0), S[:3, :3] @ (fr[12:15] * 0.2)])


def ang_deg(R):
    return float(np.degrees(np.linalg.norm(RU.rotvec(R))))


def build(a, delay):
    v = VARIANTS[a.variant]
    ck = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, a.variant, "model_*.pt")))[-1]
    cfg = make_cfg(a.variant, num_envs=a.worlds)
    cfg.domain = dataclasses.replace(cfg.domain, action_delay=(delay, delay))
    if a.episode_s:
        cfg.episode_s = a.episode_s
    _, env_cls = env_classes(v["env"])
    env = env_cls(cfg)
    npz = a.policy or os.path.join(HERE, "..", "..", "configs", "policies", f"usb_{a.variant}.npz")
    spec = RU.load_policy(npz).spec
    return env, ck, npz, spec


def reset(env, scale):
    n = env.num_envs
    env.cfg.noise_scale = scale
    ids = torch.arange(n, device=env.device)
    env._reset(ids)
    env._read()
    env._obs = env._observe(reset_ids=ids)


@torch.inference_mode()
def parity(a):
    from newton_usb_eval import load

    env, ck, npz, spec = build(a, 0)
    policy = load(env, ck)
    reset(env, a.scale)
    policy.reset()
    n = env.num_envs
    tss = [RU.UsbTaskSpace(spec) for _ in range(n)]
    pols = [RU.load_policy(npz) for _ in range(n)]
    steps = min(a.steps, env.max_episode_length - 1)
    worst = dict(obs=0.0, act=0.0, pos_mm=0.0, rot_deg=0.0)
    phase_bad = 0
    obs = env.get_observations()
    alive = np.ones(n, bool)  # a world whose episode ended (slip, artifact) leaves the comparison
    for k in range(steps):
        o = obs["policy"].double().cpu().numpy()
        act = policy(obs)
        an = act.double().cpu().numpy()
        tgts = [None] * n
        for i in range(n):
            if not alive[i]:
                continue
            S, P, P_X, X, M, w_true = state(env, i)
            ts = tss[i]
            if k == 0:
                ts.reset(S, P, P_X)
            ts.T_P_X = P_X  # (the grasp can slip in the pads: the env's E follows it)
            ts.k_lin, ts.k_rot = float(env.k_lin[i]), float(env.k_rot[i])  # the caps use the world's (randomised) spring
            w_obs = obs_wrench(env, ts, o[i], S, X)
            mine = ts.observe(P, w_true if w_obs is None else w_obs, M, w_push=w_true)
            worst["obs"] = max(worst["obs"], float(np.max(np.abs(mine - o[i]))))
            worst["act"] = max(worst["act"], float(np.max(np.abs(pols[i](mine) - an[i]))))
            tgts[i] = ts.apply(an[i])
        obs, _, dones, _ = env.step(act)
        Rt, pt = env.R_tgt.double().cpu().numpy(), env.p_tgt.double().cpu().numpy()
        alive &= ~dones.cpu().numpy()  # (a reset world's target is its new episode's)
        if not alive.any():
            print(f"step {k}: every world's episode has ended")
            break
        for i in range(n):
            if not alive[i]:
                continue
            worst["pos_mm"] = max(worst["pos_mm"], 1000.0 * float(np.linalg.norm(tgts[i][:3, 3] - pt[i])))
            worst["rot_deg"] = max(worst["rot_deg"], ang_deg(tgts[i][:3, :3] @ Rt[i].T))
            if tss[i].peck is not None and int(env.s_phase[i]) != tss[i].peck.phase:
                phase_bad += 1
    print(json.dumps({"variant": a.variant, "worlds": n, "steps": k + 1, "worlds_to_the_end": int(alive.sum()),
                      "scale": a.scale, **worst,
                      "peck_phase_mismatches": phase_bad}, indent=1))
    # (the action: float64 numpy against float32 torch through a GRU, 1e-2 of a step's mm / 1.5 deg)
    ok = worst["obs"] < 1e-3 and worst["act"] < 1e-2 and worst["pos_mm"] < 1e-3 and worst["rot_deg"] < 1e-3 and not phase_bad
    print("PARITY", "OK" if ok else "FAILED")
    return 0 if ok else 1


@torch.inference_mode()
def evaluate(a):
    env, ck, npz, spec = build(a, a.delay)
    reset(env, a.scale)
    n = env.num_envs
    rng = np.random.default_rng(a.seed)
    tss = [RU.UsbTaskSpace(spec) for _ in range(n)]
    pols = [RU.load_policy(npz) for _ in range(n)]
    M0 = [None] * n
    e = spec["env"]
    a.wrench_noise = list(e["wrench_noise"]) if a.wrench_noise is None else a.wrench_noise  # default: as trained
    a.wrench_bias = list(e["wrench_bias"]) if a.wrench_bias is None else a.wrench_bias
    bias = np.concatenate([rng.uniform(-1, 1, (n, 3)) * a.wrench_bias[0], rng.uniform(-1, 1, (n, 3)) * a.wrench_bias[1]], 1)
    nz = np.array([a.wrench_noise[0]] * 3 + [a.wrench_noise[1]] * 3)
    steps = env.max_episode_length - 1
    adv = np.full((steps, n), np.nan)
    seated = np.zeros((steps, n), bool)
    voided = np.zeros(n, bool)
    for k in range(steps):
        acts = np.zeros((n, 6))
        for i in range(n):
            S, P, P_X, X, M, w_true = state(env, i)
            ts = tss[i]
            if k == 0:
                ts.reset(S, P, P_X)
                M0[i] = M
            ts.T_P_X = P_X
            ts.k_lin, ts.k_rot = float(env.k_lin[i]), float(env.k_rot[i])  # (the robot: its admittance's stiffness)
            w = w_true + rng.standard_normal(6) * nz + bias[i]
            if a.wrench_torque == "zero":
                w[3:] = 0.0
            Mi = (M0[i] if a.in_hand == "frozen" else M)
            o = ts.observe(P, w, Mi, w_push=w)
            acts[i] = pols[i](o)
            r = RU.SeatDetector(1.0, 0.0, 0.0).ref(ts) if ts.peck is not None else None
            if ts.peck is None:  # (the plug-held kind: the first push over 1 N)
                det = getattr(ts, "_det", None) or RU.SeatDetector(1.0, 0.0, 0.0)
                ts._det = det
                det(ts, 0.0)
                r = det.h_touch
            adv[k, i] = np.nan if r is None else 1000.0 * (r - float(ts.p_rel[2]))
            ts.apply(acts[i])
        env.step(torch.as_tensor(acts, dtype=torch.float32, device=env.device))
        seated[k] = env.plug_state()[3].cpu().numpy()
        voided |= env.voided.cpu().numpy()
    end_seated = seated[-1] & ~voided
    hold = int(round(0.5 * float(spec["env"]["policy_hz"])))
    rows = []
    for thr in np.arange(4.0, 12.5, 0.5):
        ok_ = false_ = missed = 0
        for i in range(n):
            run_ = 0
            t_dec = None
            for k in range(steps):
                run_ = run_ + 1 if (not np.isnan(adv[k, i]) and adv[k, i] >= thr) else 0
                if run_ >= hold:
                    t_dec = k
                    break
            if t_dec is not None:
                ok_ += bool(seated[t_dec, i]) and not voided[i]
                false_ += not (bool(seated[t_dec, i]) and not voided[i])
            else:
                missed += bool(end_seated[i])
        rows.append({"advance_mm": float(thr), "declared_seated": ok_ / n, "declared_not_seated": false_ / n,
                     "never_declared_but_seated": missed / n})
    out = {"variant": a.variant, "worlds": n, "scale": a.scale, "in_hand": a.in_hand, "wrench_noise": a.wrench_noise,
           "wrench_bias": a.wrench_bias, "wrench_torque": a.wrench_torque, "delay": a.delay,
           "seated_at_end": float(end_seated.mean()), "voided": float(voided.mean()), "detector": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "detector"}, indent=1))
    print("advance_mm  declared&seated  declared&NOT  missed")
    for r in rows:
        print(f"  {r['advance_mm']:5.1f}       {r['declared_seated']:6.3f}       {r['declared_not_seated']:6.3f}   "
              f"{r['never_declared_but_seated']:6.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["parity", "eval"])
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--policy", default=None, help="the exported .npz (default configs/policies/usb_<V>.npz)")
    p.add_argument("--worlds", type=int, default=None)
    p.add_argument("--scale", type=float, default=1.0, help="the pose errors' scale (1 = the training range)")
    p.add_argument("--steps", type=int, default=300, help="parity: steps compared")
    p.add_argument("--episode_s", type=float, default=None)
    p.add_argument("--in_hand", default="tracked", choices=["tracked", "frozen"])
    p.add_argument("--wrench_noise", type=float, nargs=2, default=None, help="[N, N m] (default: the training's)")
    p.add_argument("--wrench_bias", type=float, nargs=2, default=None, help="[N, N m] (default: the training's)")
    p.add_argument("--wrench_torque", default="keep", choices=["keep", "zero"])
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="eval: write the result here (json)")
    a = p.parse_args()
    a.worlds = a.worlds or (32 if a.cmd == "parity" else 256)
    sys.exit(parity(a) if a.cmd == "parity" else evaluate(a))


if __name__ == "__main__":
    main()
